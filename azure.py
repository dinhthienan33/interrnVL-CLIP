"""
Azure Blob Storage utilities for InternVL indexing system.
"""

from pathlib import Path
import mimetypes
import json
from io import BytesIO

from azure.identity import ClientSecretCredential
from azure.storage.blob import BlobServiceClient, ContentSettings
from PIL import Image

from .config import AzureConfig
from dotenv import load_dotenv

load_dotenv()
def create_azure_client(config: AzureConfig = None) -> BlobServiceClient:
    """
    Create Azure Blob Service Client.
    
    Args:
        config: Azure configuration. If None, uses default config.
        
    Returns:
        BlobServiceClient instance
    """
    if config is None:
        config = AzureConfig()
    
    credentials = ClientSecretCredential(
        client_id=config.client_id,
        client_secret=config.client_secret,
        tenant_id=config.tenant_id
    )
    
    blob_service_client = BlobServiceClient(
        account_url=config.account_url, 
        credential=credentials
    )
    
    print("✅ Azure client created successfully")
    return blob_service_client

def push_image_to_azure(image_array, blob_name, container_name, blob_client, 
                       image_format="JPEG", quality=95):
    try:
        if image_array.dtype != 'uint8':
            image_array = (image_array * 255).astype('uint8')
        
        pil_image = Image.fromarray(image_array)
        
        buffer = BytesIO()
        
        if image_format.upper() in ["JPEG", "JPG"]:
            pil_image.save(buffer, format="JPEG", quality=quality)
        elif image_format.upper() == "PNG":
            pil_image.save(buffer, format="PNG", optimize=True)
        elif image_format.upper() == "WEBP":
            pil_image.save(buffer, format="WebP", quality=quality, method=6)
        elif image_format.upper() == "BMP":
            pil_image.save(buffer, format="BMP")
        elif image_format.upper() == "TIFF":
            pil_image.save(buffer, format="TIFF", compression="lzw")
        else:
            pil_image.save(buffer, format=image_format.upper())
        
        buffer.seek(0)
        
        container_client = blob_client.get_container_client(container_name)
        
        container_client.upload_blob(
            name=blob_name,
            data=buffer.getvalue(), 
            overwrite=True,
            content_settings=ContentSettings(content_type=f'image/{image_format.lower()}')
        )
        
        print(f"✅ Uploaded image: {blob_name} to container: {container_name}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to upload image {blob_name}: {e}")
        return False

def push_file_to_azure(
    file_obj, blob_name, container_name, blob_service_client,
    *, content_type=None, metadata=None, overwrite=True
) -> bool:
    try:
        data_bytes = None
        data_stream = None
        derived_ct = None

        # If caller didn't provide content_type, try to guess from file path or blob name
        if content_type is None:
            import mimetypes
            guess_name = None
            if isinstance(file_obj, (str, Path)):
                guess_name = str(file_obj)
            if not guess_name:
                guess_name = blob_name
            derived_ct, _ = mimetypes.guess_type(guess_name)

        # Normalize inputs
        if isinstance(file_obj, (str, Path)):
            file_path = Path(file_obj)
            data_stream = file_path.open("rb")
        elif isinstance(file_obj, (bytes, bytearray)):
            data_bytes = bytes(file_obj)
        else:
            data_stream = file_obj

        container_client = blob_service_client.get_container_client(container_name)

        # Build kwargs for upload_blob
        upload_kwargs = {
            "name": blob_name,
            "overwrite": overwrite,
        }

        # Set content settings only if we have a content type
        final_ct = content_type or derived_ct
        if final_ct:
            upload_kwargs["content_settings"] = ContentSettings(content_type=final_ct)

        if metadata:
            upload_kwargs["metadata"] = {str(k): str(v) for k, v in metadata.items()}

        # Do the upload
        if data_bytes is not None:
            container_client.upload_blob(data=data_bytes, **upload_kwargs)
        else:
            with data_stream:
                container_client.upload_blob(data=data_stream, **upload_kwargs)

        print(f"✅ Uploaded blob '{blob_name}' to container '{container_name}'")
        return True

    except Exception as e:
        print(f"❌ Failed to upload blob '{blob_name}': {e}")
        return False

def push_json_to_azure(json_data, blob_name, container_name, blob_client):
    try:
        if isinstance(json_data, dict):
            json_string = json.dumps(json_data, indent=2, ensure_ascii=False)
        else:
            json_string = str(json_data)
        
        json_bytes = json_string.encode('utf-8')
        
        container_client = blob_client.get_container_client(container_name)
        
        container_client.upload_blob(
            name=blob_name,
            data=json_bytes,
            overwrite=True,
            content_settings=ContentSettings(content_type='application/json')
        )
        
        print(f"✅ Uploaded JSON: {blob_name} to container: {container_name}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to upload JSON {blob_name}: {e}")
        return False

def ensure_container_exists(container_name, blob_client):
    try:
        container_client = blob_client.get_container_client(container_name)
        container_client.get_container_properties()
        print(f"✅ Container '{container_name}' already exists")
        return True
        
    except Exception as e:
        if "ContainerNotFound" in str(e) or "404" in str(e):
            try:
                blob_client.create_container(container_name)
                print(f"✅ Created new container: '{container_name}'")
                return True
            except Exception as create_error:
                print(f"❌ Failed to create container '{container_name}': {create_error}")
                return False
        else:
            print(f"❌ Error checking container '{container_name}': {e}")
            return False


