"""
Configuration management for InternVL indexing system.
"""

from dataclasses import dataclass
from typing import Optional
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass
class AzureConfig:
    """Azure Blob Storage configuration."""
    client_id: str = os.getenv('AZURE_CLIENT_ID')
    client_secret: str = os.getenv('AZURE_CLIENT_SECRET')
    tenant_id: str = os.getenv('AZURE_TENANT_ID')
    account_url: str = os.getenv('AZURE_ACCOUNT_URL')


@dataclass
class ModelConfig:
    """InternVL model configuration."""
    model_id: str = os.getenv('MODEL_ID')
    trust_remote_code: bool = True
    low_cpu_mem_usage: bool = True
    use_cuda: bool = True
    
    def get_device(self):
        """Get the appropriate device for model inference."""
        import torch
        return torch.device("cuda" if self.use_cuda and torch.cuda.is_available() else "cpu")
    
    def get_compute_dtype(self):
        """Get the appropriate compute dtype for the device."""
        import torch
        device = self.get_device()
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            return torch.float32


@dataclass
class IndexingConfig:
    """Main indexing configuration."""
    # Container names
    container_name: str = 'keyframesfinal'
    metadata_container: str = 'json-cont'
    index_container: str = 'bin-cont'
    
    # Output configuration
    output_prefix: str = 'internvl-g'
    model_name: str = 'internvl-g'
    
    # Processing parameters
    batch_size: int = 32
    max_images: Optional[int] = None
    
    # File naming
    @property
    def json_filename(self) -> str:
        return f'image_path_{self.output_prefix}.json'
    
    @property
    def bin_filename(self) -> str:
        return f'{self.model_name}_indexing.bin'


def get_default_config() -> tuple[AzureConfig, ModelConfig, IndexingConfig]:
    """Get default configuration objects."""
    return AzureConfig(), ModelConfig(), IndexingConfig()


def load_config_from_env() -> tuple[AzureConfig, ModelConfig, IndexingConfig]:
    """Load configuration from environment variables."""
    # Azure config from environment
    azure_config = AzureConfig(
        client_id=os.getenv('AZURE_CLIENT_ID', AzureConfig.client_id),
        client_secret=os.getenv('AZURE_CLIENT_SECRET', AzureConfig.client_secret),
        tenant_id=os.getenv('AZURE_TENANT_ID', AzureConfig.tenant_id),
        account_url=os.getenv('AZURE_ACCOUNT_URL', AzureConfig.account_url)
    )
    
    # Model config from environment
    model_config = ModelConfig(
        model_id=os.getenv('MODEL_ID', ModelConfig.model_id),
        use_cuda=os.getenv('USE_CUDA', 'true').lower() == 'true'
    )
    
    # Indexing config from environment
    indexing_config = IndexingConfig(
        container_name=os.getenv('CONTAINER_NAME', IndexingConfig.container_name),
        metadata_container=os.getenv('METADATA_CONTAINER', IndexingConfig.metadata_container),
        index_container=os.getenv('INDEX_CONTAINER', IndexingConfig.index_container),
        output_prefix=os.getenv('OUTPUT_PREFIX', IndexingConfig.output_prefix),
        model_name=os.getenv('MODEL_NAME', IndexingConfig.model_name),
        batch_size=int(os.getenv('BATCH_SIZE', str(IndexingConfig.batch_size))),
        max_images=int(os.getenv('MAX_IMAGES')) if os.getenv('MAX_IMAGES') else None
    )
    
    return azure_config, model_config, indexing_config
