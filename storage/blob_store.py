import logging
import os
import shutil
from typing import Optional

from config import settings

logger = logging.getLogger(__name__)


class BlobStore:
    """
    S3 / MinIO compatible object storage client with automatic local disk fallback.
    Only attempts S3 initialization when S3_ENDPOINT_URL, S3_ACCESS_KEY, and
    S3_SECRET_KEY are explicitly configured via environment variables.
    """

    def __init__(self):
        self.endpoint_url = settings.s3_endpoint_url
        self.access_key = settings.s3_access_key
        self.secret_key = settings.s3_secret_key
        self.bucket_name = settings.s3_bucket_name
        self.region = settings.s3_region
        self.local_storage_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "storage_data"
        )
        os.makedirs(self.local_storage_dir, exist_ok=True)

        self.s3_client = None
        if self.endpoint_url and self.access_key and self.secret_key:
            self._init_client()

    def _init_client(self):
        try:
            import boto3
            from botocore.exceptions import ClientError

            self.s3_client = boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                region_name=self.region,
            )
            try:
                self.s3_client.head_bucket(Bucket=self.bucket_name)
            except ClientError:
                try:
                    self.s3_client.create_bucket(Bucket=self.bucket_name)
                    logger.info("Created object storage bucket: %s", self.bucket_name)
                except Exception as create_err:
                    logger.warning(
                        "Could not create bucket '%s': %s. Using local disk storage.",
                        self.bucket_name,
                        create_err,
                    )
                    self.s3_client = None
        except Exception as exc:
            logger.warning("S3 client initialization failed (%s). Using local disk storage.", exc)
            self.s3_client = None

    def _safe_local_path(self, object_name: str) -> str:
        normalized = os.path.normpath(object_name.replace("/", os.sep)).lstrip(os.sep)
        full_path = os.path.abspath(os.path.join(self.local_storage_dir, normalized))
        base_dir = os.path.abspath(self.local_storage_dir)
        if not full_path.startswith(base_dir + os.sep) and full_path != base_dir:
            raise ValueError("Invalid object path outside storage directory.")
        return full_path

    def upload_bytes(self, data: bytes, object_name: str, content_type: str = "application/octet-stream") -> str:
        """Uploads binary bytes to object storage (or local disk fallback) and returns a URI."""
        if self.s3_client:
            try:
                self.s3_client.put_object(
                    Bucket=self.bucket_name,
                    Key=object_name,
                    Body=data,
                    ContentType=content_type,
                )
                return f"s3://{self.bucket_name}/{object_name}"
            except Exception as exc:
                logger.error("S3 upload failed, falling back to local disk: %s", exc)

        local_path = self._safe_local_path(object_name)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        with open(local_path, "wb") as f:
            f.write(data)
        return f"local://{object_name}"

    def upload_file(
        self,
        file_path: str,
        object_name: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> str:
        """Uploads a local file into object storage (or local disk fallback)."""
        if not object_name:
            object_name = os.path.basename(file_path)

        if self.s3_client:
            try:
                extra_args = {"ContentType": content_type} if content_type else None
                self.s3_client.upload_file(file_path, self.bucket_name, object_name, ExtraArgs=extra_args)
                return f"s3://{self.bucket_name}/{object_name}"
            except Exception as exc:
                logger.error("S3 upload error for %s: %s", file_path, exc)

        local_path = self._safe_local_path(object_name)
        if os.path.abspath(file_path) != local_path:
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            shutil.copy2(file_path, local_path)
        return f"local://{object_name}"

    def get_bytes(self, uri_or_key: str) -> bytes:
        """Retrieves binary content by S3 URI, local URI, or object key."""
        if uri_or_key.startswith("s3://"):
            bucket, _, key = uri_or_key[5:].partition("/")
            if self.s3_client:
                response = self.s3_client.get_object(Bucket=bucket, Key=key)
                return response["Body"].read()

        if uri_or_key.startswith("local://"):
            local_path = self._safe_local_path(uri_or_key[8:])
            with open(local_path, "rb") as f:
                return f.read()

        local_path = self._safe_local_path(uri_or_key)
        if os.path.exists(local_path):
            with open(local_path, "rb") as f:
                return f.read()

        if self.s3_client:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=uri_or_key)
            return response["Body"].read()

        raise FileNotFoundError(f"Object {uri_or_key} not found in S3 or local storage.")

    def delete(self, uri_or_key: str) -> bool:
        """Deletes an object from storage."""
        success = True
        if uri_or_key.startswith("s3://") and self.s3_client:
            bucket, _, key = uri_or_key[5:].partition("/")
            try:
                self.s3_client.delete_object(Bucket=bucket, Key=key)
            except Exception as exc:
                logger.error("Failed to delete %s from S3: %s", uri_or_key, exc)
                success = False

        key = uri_or_key[8:] if uri_or_key.startswith("local://") else uri_or_key
        if not key.startswith("s3://"):
            local_path = self._safe_local_path(key)
            if os.path.exists(local_path):
                try:
                    os.remove(local_path)
                except OSError as exc:
                    logger.error("Failed to delete local file %s: %s", local_path, exc)
                    success = False
        return success


blob_store = BlobStore()
