"""boto3 helper for storing/retrieving raw documents in S3.

Used as an optional durability layer: uploaded docs get archived to S3
before/after local ingestion, so raw sources aren't only on the EC2 disk.
"""
import os
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


def get_s3_client():
    return boto3.client("s3", region_name=os.getenv("AWS_REGION", "us-east-1"))


def upload_document(local_path: Path, bucket: str | None = None, key_prefix: str = "raw-docs") -> str:
    """Upload a local file to S3 and return its S3 key.

    Args:
        local_path: Path to the local file to upload.
        bucket: Target S3 bucket (defaults to S3_BUCKET env var).
        key_prefix: Folder-like prefix under which to store the file.

    Returns:
        The S3 object key the file was stored under.
    """
    bucket = bucket or os.getenv("S3_BUCKET")
    if not bucket:
        raise ValueError("No S3 bucket configured (set S3_BUCKET env var).")

    s3 = get_s3_client()
    key = f"{key_prefix}/{local_path.name}"

    s3.upload_file(str(local_path), bucket, key)
    return key


def download_document(key: str, destination: Path, bucket: str | None = None) -> Path:
    """Download a file from S3 to a local path.

    Args:
        key: S3 object key to download.
        destination: Local path to write the file to.
        bucket: Source S3 bucket (defaults to S3_BUCKET env var).

    Returns:
        The local destination path.
    """
    bucket = bucket or os.getenv("S3_BUCKET")
    if not bucket:
        raise ValueError("No S3 bucket configured (set S3_BUCKET env var).")

    s3 = get_s3_client()
    try:
        s3.download_file(bucket, key, str(destination))
    except ClientError as exc:
        raise FileNotFoundError(f"Could not find {key} in bucket {bucket}") from exc

    return destination
