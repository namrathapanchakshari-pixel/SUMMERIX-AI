import os


def r2_is_configured():
    return all(
        os.getenv(name)
        for name in (
            "R2_ENDPOINT_URL",
            "R2_ACCESS_KEY_ID",
            "R2_SECRET_ACCESS_KEY",
            "R2_BUCKET",
        )
    )


def get_r2_client():
    if not r2_is_configured():
        return None
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name=os.getenv("R2_REGION", "auto"),
    )


def upload_object(key, file_path=None, data=None, content_type=None):
    client = get_r2_client()
    if client is None:
        return False
    extra_args = {}
    if content_type:
        extra_args["ContentType"] = content_type
    if file_path:
        client.upload_file(file_path, os.environ["R2_BUCKET"], key, ExtraArgs=extra_args or None)
    else:
        client.put_object(
            Bucket=os.environ["R2_BUCKET"],
            Key=key,
            Body=data,
            **extra_args,
        )
    return True


def download_object(key, destination):
    client = get_r2_client()
    if client is None:
        return False
    client.download_file(os.environ["R2_BUCKET"], key, destination)
    return True


def delete_object(key):
    client = get_r2_client()
    if client is None:
        return False
    client.delete_object(Bucket=os.environ["R2_BUCKET"], Key=key)
    return True


def find_object_key(filename):
    client = get_r2_client()
    if client is None or not filename:
        return None
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=os.environ["R2_BUCKET"]):
        for item in page.get("Contents", []) or []:
            key = item.get("Key", "")
            if key == filename or key.endswith("_" + filename):
                return key
    return None


def ensure_local_object(filename, destination):
    key = find_object_key(filename)
    if not key:
        return False
    return download_object(key, destination)
