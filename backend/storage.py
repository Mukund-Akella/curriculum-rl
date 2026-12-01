"""
Optional S3 copy of trained model files, so evaluation works on a worker that
didn't train the model. Enabled by setting MODELS_S3_BUCKET; when it's unset or
empty every function here does nothing and models stay local-only.
Credentials come from boto3's default chain (env vars, ~/.aws, or an IAM role).
"""

import logging
import os

import boto3

MODELS_DIR = "/app/models"
S3_KEY_PREFIX = "models/"

logger = logging.getLogger(__name__)


def _bucket():
    """The configured bucket, or None. docker-compose passes unset vars as ''."""
    return os.environ.get("MODELS_S3_BUCKET") or None


def _client():
    # An empty AWS_DEFAULT_REGION (also from docker-compose) makes boto3 build an
    # invalid endpoint, so fall back to us-east-1. S3 redirects to the bucket's region.
    region = boto3.session.Session().region_name or "us-east-1"
    return boto3.client("s3", region_name=region)


def model_filename(run_id):
    # Stable-Baselines3 appends .zip to the path given to model.save
    return f"run_{run_id}.zip"


def upload_model(run_id):
    """
    Upload the local model for run_id to S3. Failures are logged, not raised,
    so a storage problem never fails a training run; the local copy is kept.
    """
    bucket = _bucket()
    if bucket is None:
        return
    filename = model_filename(run_id)
    try:
        _client().upload_file(os.path.join(MODELS_DIR, filename), bucket, S3_KEY_PREFIX + filename)
    except Exception:
        logger.exception("Failed to upload model for run %s to s3://%s; keeping local copy only", run_id, bucket)


def download_model(run_id):
    """
    Download the model for run_id from S3 unless it's already on local disk.
    Errors propagate, so a missing model fails the evaluation with a clear message.
    """
    bucket = _bucket()
    if bucket is None:
        return
    filename = model_filename(run_id)
    local_path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(local_path):
        return
    os.makedirs(MODELS_DIR, exist_ok=True)
    _client().download_file(bucket, S3_KEY_PREFIX + filename, local_path)


def delete_model(run_id):
    """Delete the S3 copy of the model for run_id. Deleting a missing object is not an error."""
    bucket = _bucket()
    if bucket is None:
        return
    _client().delete_object(Bucket=bucket, Key=S3_KEY_PREFIX + model_filename(run_id))
