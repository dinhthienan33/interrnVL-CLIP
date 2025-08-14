"""
InternVL model wrapper for image feature extraction.
"""

import torch
from transformers import AutoModel, AutoProcessor
from typing import Optional
from PIL import Image
import numpy as np

from .config import ModelConfig


class InternVLModel:
    """
    InternVL model wrapper for image feature extraction.
    """
    
    def __init__(self, config: ModelConfig = None):
        """
        Initialize InternVL model.
        
        Args:
            config: Model configuration. If None, uses default config.
        """
        self.config = config or ModelConfig()
        self.device = self.config.get_device()
        self.compute_dtype = self.config.get_compute_dtype()
        
        print(f"🚀 Using device: {self.device}")
        print(f"📊 Using compute dtype: {self.compute_dtype}")
        
        self.model = None
        self.processor = None
        
        self._load_model()
        self._load_processor()
    
    def _load_model(self):
        """Load the InternVL model."""
        print(f"\n🔄 Loading model: {self.config.model_id}")
        try:
            self.model = AutoModel.from_pretrained(
                self.config.model_id,
                trust_remote_code=self.config.trust_remote_code,
                torch_dtype=self.compute_dtype,
                low_cpu_mem_usage=self.config.low_cpu_mem_usage,
            )
            self.model.to(self.device)
            self.model.eval()
            print("✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Model loading failed: {e}")
            raise
    
    def _load_processor(self):
        """Load the InternVL processor."""
        print(f"\n🔄 Loading processor: {self.config.model_id}")
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.config.model_id, 
                trust_remote_code=self.config.trust_remote_code
            )
            print("✅ Processor loaded successfully")
        except Exception as e:
            print(f"❌ Processor loading failed: {e}")
            raise
    
    def encode_image(self, image: Image.Image) -> np.ndarray:
        """
        Encode a single image to feature vector.
        
        Args:
            image: PIL Image object
            
        Returns:
            Feature vector as numpy array
        """
        if self.model is None or self.processor is None:
            raise ValueError("Model or processor not loaded")
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Process image
        inputs = self.processor(images=image, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            # Preferred path (CLIP-style)
            if hasattr(self.model, "encode_image"):
                feats = self.model.encode_image(pixel_values=inputs["pixel_values"])
            else:
                # Fallback if the wrapper lacks encode_image
                outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
                feats = outputs.pooler_output
            
            # Convert to numpy
            features = feats.detach().cpu().numpy().astype("float32")
        
        return features
    
    def is_ready(self) -> bool:
        """Check if model and processor are loaded and ready."""
        return self.model is not None and self.processor is not None
