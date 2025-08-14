"""
Main indexing pipeline for InternVL image processing with Azure Blob Storage.
"""

import os
import io
from typing import Optional, Tuple, Dict
import numpy as np
import faiss
from tqdm import tqdm
from PIL import Image

from .azure import (
    create_azure_client, 
    ensure_container_exists, 
    push_file_to_azure, 
    push_json_to_azure
)
from .custom_model import InternVLModel
from .config import AzureConfig, ModelConfig, IndexingConfig


class ImageIndexer:
    """
    Main image indexing pipeline using InternVL and Azure Blob Storage.
    """
    
    def __init__(
        self, 
        azure_config: AzureConfig = None,
        model_config: ModelConfig = None,
        indexing_config: IndexingConfig = None
    ):
        """
        Initialize the image indexer.
        
        Args:
            azure_config: Azure configuration
            model_config: Model configuration  
            indexing_config: Indexing configuration
        """
        self.azure_config = azure_config or AzureConfig()
        self.model_config = model_config or ModelConfig()
        self.indexing_config = indexing_config or IndexingConfig()
        
        # Initialize Azure client
        self.azure_client = create_azure_client(self.azure_config)
        
        # Initialize model
        print("🤖 Initializing InternVL model...")
        self.model = InternVLModel(self.model_config)
        
        print("✅ ImageIndexer initialized successfully!")
    
    def run_indexing(self) -> Tuple[faiss.Index, Dict[int, str], np.ndarray]:
        """
        Run the complete indexing pipeline.
        
        Returns:
            Tuple of (FAISS index, image ID to path mapping, embeddings)
        """
        print(f"🔍 Starting Azure-based indexing process...")
        print(f"📦 Source container: {self.indexing_config.container_name}")
        print(f"📦 Output index container: {self.indexing_config.index_container}")
        print(f"📋 Output prefix: {self.indexing_config.output_prefix}")
        print(f"🔢 Batch size: {self.indexing_config.batch_size}")
        
        # Ensure containers exist
        self._ensure_containers_exist()
        
        # Process images and extract features
        features, id2img_fps = self._process_images()
        
        # Create and save FAISS index
        index, embeddings = self._create_faiss_index(features)
        
        # Save outputs to Azure
        self._save_outputs(index, id2img_fps)
        
        print(f"✅ Azure-based indexing completed successfully!")
        print(f"☁️ Output files in Azure:")
        print(f"   - FAISS index: {self.indexing_config.bin_filename} (in container: {self.indexing_config.index_container})")
        print(f"   - JSON mapping: {self.indexing_config.json_filename} (in container: {self.indexing_config.metadata_container})")
        
        return index, id2img_fps, embeddings
    
    def _ensure_containers_exist(self):
        """Ensure all required Azure containers exist."""
        print(f"🔧 Ensuring containers exist...")
        ensure_container_exists(self.indexing_config.container_name, self.azure_client)
        ensure_container_exists(self.indexing_config.index_container, self.azure_client)
        ensure_container_exists(self.indexing_config.metadata_container, self.azure_client)
    
    def _process_images(self) -> Tuple[list, Dict[int, str]]:
        """
        Process all images from Azure container and extract features.
        
        Returns:
            Tuple of (feature list, image ID to path mapping)
        """
        print(f"📥 Fetching images from Azure container: {self.indexing_config.container_name}")
        
        features = []
        id2img_fps = {}
        image_id = 0
        processed_count = 0
        
        # Get container client and blob list
        container_client = self.azure_client.get_container_client(self.indexing_config.container_name)
        blob_list = list(container_client.list_blobs())
        total_blobs = len(blob_list)
        
        # Apply max_images limit if specified
        if self.indexing_config.max_images is not None:
            blob_list = blob_list[:self.indexing_config.max_images]
            total_blobs = len(blob_list)
            print(f"🔢 Limited to {total_blobs} images (max_images={self.indexing_config.max_images})")
        
        print(f"📊 Processing {total_blobs} images...")
        
        for blob in tqdm(blob_list, desc="Processing images"):
            try:
                # Download image data
                blob_client_instance = container_client.get_blob_client(blob.name)
                image_data = blob_client_instance.download_blob().readall()
                
                # Load and process image
                image = Image.open(io.BytesIO(image_data))
                
                # Extract features using the model
                batch_features = self.model.encode_image(image)
                features.append(batch_features)
                
                # Add image path mapping
                id2img_fps[image_id] = blob.name
                image_id += 1
                processed_count += 1
                
            except Exception as e:
                print(f"⚠️ Failed to process {blob.name}: {e}")
                continue
        
        if not features:
            raise ValueError("No features were extracted from images")
        
        print(f"✅ Successfully processed {processed_count} images")
        return features, id2img_fps
    
    def _create_faiss_index(self, features: list) -> Tuple[faiss.Index, np.ndarray]:
        """
        Create FAISS index from extracted features.
        
        Args:
            features: List of feature arrays
            
        Returns:
            Tuple of (FAISS index, combined embeddings)
        """
        print(f"🔗 Combining {len(features)} feature batches...")
        image_embeddings = np.concatenate(features, axis=0)
        
        print(f"📊 Final embeddings shape: {image_embeddings.shape}")
        
        print(f"🔍 Creating FAISS index...")
        index = faiss.IndexFlatIP(image_embeddings.shape[1])
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(image_embeddings)
        
        # Add embeddings to index
        index.add(image_embeddings)
        
        print(f"📚 FAISS index created with {index.ntotal} vectors")
        
        return index, image_embeddings
    
    def _save_outputs(self, index: faiss.Index, id2img_fps: Dict[int, str]):
        """
        Save FAISS index and metadata to Azure.
        
        Args:
            index: FAISS index
            id2img_fps: Image ID to path mapping
        """
        # Save FAISS index to temporary file first
        print(f"💾 Saving FAISS index temporarily as {self.indexing_config.bin_filename}...")
        faiss.write_index(index, self.indexing_config.bin_filename)
        
        # Upload .bin file to Azure
        print(f"☁️ Uploading FAISS index to Azure container: {self.indexing_config.index_container}")
        success_bin = push_file_to_azure(
            file_obj=self.indexing_config.bin_filename,
            blob_name=self.indexing_config.bin_filename,
            container_name=self.indexing_config.index_container,
            blob_service_client=self.azure_client,
            content_type='application/octet-stream'
        )
        
        if success_bin:
            print(f"✅ Successfully uploaded {self.indexing_config.bin_filename} to container: {self.indexing_config.index_container}")
            # Clean up local file
            os.remove(self.indexing_config.bin_filename)
            print(f"🧹 Cleaned up local file: {self.indexing_config.bin_filename}")
        else:
            print(f"❌ Failed to upload {self.indexing_config.bin_filename} to Azure")
        
        # Save metadata (image paths) to metadata container
        print(f"☁️ Uploading metadata to Azure container: {self.indexing_config.metadata_container}")
        success_json = push_json_to_azure(
            id2img_fps, 
            self.indexing_config.json_filename, 
            self.indexing_config.metadata_container, 
            self.azure_client
        )
        
        if success_json:
            print(f"✅ Successfully uploaded metadata to {self.indexing_config.metadata_container} container")
        else:
            print(f"❌ Failed to upload metadata to Azure")


def run_indexing_pipeline(
    azure_config: AzureConfig = None,
    model_config: ModelConfig = None, 
    indexing_config: IndexingConfig = None
) -> Tuple[faiss.Index, Dict[int, str], np.ndarray]:
    """
    Convenience function to run the complete indexing pipeline.
    
    Args:
        azure_config: Azure configuration
        model_config: Model configuration
        indexing_config: Indexing configuration
        
    Returns:
        Tuple of (FAISS index, image ID to path mapping, embeddings)
    """
    indexer = ImageIndexer(azure_config, model_config, indexing_config)
    return indexer.run_indexing()
