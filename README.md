# InternVL Image Indexing Package

A comprehensive Python package for image indexing using InternVL model and Azure Blob Storage.

## Features

- **🤖 InternVL Integration**: Load and use OpenGVLab InternVL models for image feature extraction
- **☁️ Azure Blob Storage**: Seamless integration with Azure cloud storage
- **🔍 FAISS Indexing**: Create efficient vector search indices for similarity search
- **📊 Batch Processing**: Optimized batch processing for large-scale image datasets
- **🔧 Configurable**: Flexible configuration system with environment variable support
- **🚀 CLI Interface**: Command-line interface for easy automation

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Set up your Azure credentials (either in config or environment variables)

## Usage

### Command Line Interface

Run with default configuration:
```bash
python -m internVl.main
```

Run with custom parameters:
```bash
python -m internVl.main --container-name my-images --max-images 1000 --batch-size 64
```

Use environment variables for configuration:
```bash
export CONTAINER_NAME=my-keyframes
export MAX_IMAGES=5000
python -m internVl.main --use-env
```

### Programmatic Usage

```python
from internVl import ImageIndexer, get_default_config

# Get default configurations
azure_config, model_config, indexing_config = get_default_config()

# Customize configuration
indexing_config.container_name = 'my-images'
indexing_config.max_images = 1000
indexing_config.batch_size = 64

# Create and run indexer
indexer = ImageIndexer(azure_config, model_config, indexing_config)
index, id2img_fps, embeddings = indexer.run_indexing()

print(f"Processed {len(id2img_fps)} images")
print(f"Index has {index.ntotal} vectors")
```

### Individual Components

```python
from internVl import create_azure_client, InternVLModel
from internVl.config import AzureConfig, ModelConfig

# Create Azure client
azure_config = AzureConfig()
client = create_azure_client(azure_config)

# Initialize model
model_config = ModelConfig()
model = InternVLModel(model_config)

# Process an image
from PIL import Image
image = Image.open('path/to/image.jpg')
features = model.encode_image(image)
```

## Configuration

### Environment Variables

- `AZURE_CLIENT_ID`: Azure client ID
- `AZURE_CLIENT_SECRET`: Azure client secret  
- `AZURE_TENANT_ID`: Azure tenant ID
- `AZURE_ACCOUNT_URL`: Azure storage account URL
- `CONTAINER_NAME`: Source images container
- `METADATA_CONTAINER`: Output metadata container
- `INDEX_CONTAINER`: Output index container
- `MODEL_ID`: HuggingFace model ID
- `BATCH_SIZE`: Processing batch size
- `MAX_IMAGES`: Maximum number of images to process

### Configuration Classes

- `AzureConfig`: Azure Blob Storage settings
- `ModelConfig`: InternVL model settings
- `IndexingConfig`: Indexing pipeline settings

## Output

The indexing process creates two main outputs in Azure Blob Storage:

1. **FAISS Index** (`.bin` file): Binary vector search index
2. **Metadata** (`.json` file): Mapping from image IDs to blob paths

## Examples

### Basic Usage
```bash
python -m internVl.main
```

### Custom Container
```bash
python -m internVl.main --container-name my-keyframes
```

### Limited Processing
```bash
python -m internVl.main --max-images 1000 --batch-size 32
```

### CPU-Only Mode
```bash
python -m internVl.main --no-cuda
```

## Requirements

See `requirements.txt` for full dependency list. Key dependencies:

- PyTorch (CUDA-enabled recommended)
- Transformers
- FAISS
- Azure Storage SDK
- Pillow
- NumPy

## Architecture

```
internVl/
├── __init__.py          # Package initialization
├── config.py            # Configuration management
├── azure.py             # Azure Blob Storage utilities
├── custom_model.py      # InternVL model wrapper
├── indexer.py           # Main indexing pipeline
├── main.py              # CLI interface
└── requirements.txt     # Dependencies
```
