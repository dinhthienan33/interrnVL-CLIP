"""
InternVL Indexing Package
=========================

A comprehensive package for image indexing using InternVL model and Azure Blob Storage.

Components:
- azure: Azure Blob Storage utilities
- custom_model: InternVL model wrapper
- indexer: Main indexing pipeline
- config: Configuration management
"""

from .azure import (
    create_azure_client,
    push_image_to_azure,
    push_file_to_azure,
    push_json_to_azure,
    ensure_container_exists
)

from .custom_model import InternVLModel
from .indexer import ImageIndexer
from .config import IndexingConfig

__version__ = "1.0.0"
__author__ = "AIC2025 Team"

__all__ = [
    "create_azure_client",
    "push_image_to_azure", 
    "push_file_to_azure",
    "push_json_to_azure",
    "ensure_container_exists",
    "InternVLModel",
    "ImageIndexer",
    "IndexingConfig"
]
