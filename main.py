"""
Main script for InternVL image indexing pipeline.

This script provides a command-line interface for running the complete
image indexing pipeline using InternVL model and Azure Blob Storage.
"""

import argparse
import sys
from typing import Optional

from .config import get_default_config, load_config_from_env, AzureConfig, ModelConfig, IndexingConfig
from .indexer import run_indexing_pipeline


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="InternVL Image Indexing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  python -m internVl.main
  
  # Run with custom container
  python -m internVl.main --container-name my-images
  
  # Run with limited number of images  
  python -m internVl.main --max-images 1000
  
  # Run with custom batch size
  python -m internVl.main --batch-size 64
        """
    )
    
    # Container configuration
    parser.add_argument(
        '--container-name', 
        type=str, 
        default='keyframesfinal',
        help='Source images container name (default: keyframesfinal)'
    )
    parser.add_argument(
        '--metadata-container', 
        type=str, 
        default='json-cont',
        help='Output metadata container name (default: json-cont)'
    )
    parser.add_argument(
        '--index-container', 
        type=str, 
        default='bin-cont',
        help='Output FAISS index container name (default: bin-cont)'
    )
    
    # Processing configuration
    parser.add_argument(
        '--output-prefix', 
        type=str, 
        default='internvl-g',
        help='Prefix for output files (default: internvl-g)'
    )
    parser.add_argument(
        '--model-name', 
        type=str, 
        default='internvl-g',
        help='Model identifier for naming (default: internvl-g)'
    )
    parser.add_argument(
        '--batch-size', 
        type=int, 
        default=32,
        help='Processing batch size (default: 32)'
    )
    parser.add_argument(
        '--max-images', 
        type=int, 
        default=None,
        help='Maximum number of images to process (default: all)'
    )
    
    # Model configuration
    parser.add_argument(
        '--model-id', 
        type=str, 
        default='OpenGVLab/InternVL-14B-224px',
        help='HuggingFace model ID (default: OpenGVLab/InternVL-14B-224px)'
    )
    parser.add_argument(
        '--no-cuda', 
        action='store_true',
        help='Disable CUDA and use CPU only'
    )
    
    # Environment configuration
    parser.add_argument(
        '--use-env', 
        action='store_true',
        help='Load configuration from environment variables'
    )
    
    return parser.parse_args()


def create_configs_from_args(args) -> tuple[AzureConfig, ModelConfig, IndexingConfig]:
    """Create configuration objects from command line arguments."""
    
    if args.use_env:
        # Load from environment variables
        azure_config, model_config, indexing_config = load_config_from_env()
    else:
        # Use default configuration
        azure_config, model_config, indexing_config = get_default_config()
    
    # Override with command line arguments
    indexing_config.container_name = args.container_name
    indexing_config.metadata_container = args.metadata_container
    indexing_config.index_container = args.index_container
    indexing_config.output_prefix = args.output_prefix
    indexing_config.model_name = args.model_name
    indexing_config.batch_size = args.batch_size
    indexing_config.max_images = args.max_images
    
    model_config.model_id = args.model_id
    model_config.use_cuda = not args.no_cuda
    
    return azure_config, model_config, indexing_config


def print_configuration(azure_config: AzureConfig, model_config: ModelConfig, indexing_config: IndexingConfig):
    """Print the current configuration."""
    print("📋 Configuration:")
    print(f"   Source container: {indexing_config.container_name}")
    print(f"   Metadata container: {indexing_config.metadata_container}")
    print(f"   Index container: {indexing_config.index_container}")
    print(f"   Output prefix: {indexing_config.output_prefix}")
    print(f"   Model name: {indexing_config.model_name}")
    print(f"   Batch size: {indexing_config.batch_size}")
    print(f"   Max images: {indexing_config.max_images or 'All'}")
    print(f"   Model ID: {model_config.model_id}")
    print(f"   Use CUDA: {model_config.use_cuda}")
    print(f"   Azure URL: {azure_config.account_url}")
    print()


def main():
    """Main entry point for the indexing pipeline."""
    try:
        # Parse command line arguments
        args = parse_arguments()
        
        # Create configuration objects
        azure_config, model_config, indexing_config = create_configs_from_args(args)
        
        # Print configuration
        print_configuration(azure_config, model_config, indexing_config)
        
        # Run indexing pipeline
        print("🚀 Starting indexing pipeline...")
        index, id2img_fps, embeddings = run_indexing_pipeline(
            azure_config=azure_config,
            model_config=model_config,
            indexing_config=indexing_config
        )
        
        # Print results
        print(f"\n🎉 Indexing completed successfully!")
        print(f"📊 Results:")
        print(f"   - Total images indexed: {len(id2img_fps)}")
        print(f"   - Embedding dimensions: {embeddings.shape[1]}")
        print(f"   - FAISS index size: {index.ntotal} vectors")
        print(f"   - Memory usage: {embeddings.nbytes / 1024 / 1024:.1f} MB")
        
    except KeyboardInterrupt:
        print("\n🛑 Indexing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Indexing failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
