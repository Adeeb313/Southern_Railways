#!/usr/bin/env python3
"""Upload/sync a local file or directory to a GCS bucket, driven by a .env file.

Uses S3-style HMAC credentials against GCS's XML API interop endpoint
(storage.googleapis.com) via boto3 -- no google-cloud-storage SDK needed.

Usage:
    python upload_to_gcs.py [path/to/.env]

If no .env path is given, looks for .env next to this script.

Requires: pip install boto3
"""

from __future__ import annotations

import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def fail(message: str) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


def confirm(prompt: str) -> bool:
    answer = input(f"{prompt} [y/n]: ").strip().lower()
    return answer in ("y", "yes")


def parse_bucket_uri(uri: str) -> tuple[str, str]:
    stripped = uri[len("gs://"):] if uri.startswith("gs://") else uri
    stripped = stripped.lstrip("/")
    bucket_name, _, prefix = stripped.partition("/")
    if not bucket_name:
        fail(f"Invalid GCS_BUCKET: '{uri}'. Must include a bucket name, e.g. gs://bucket-name/prefix")
    return bucket_name, prefix.rstrip("/")


def local_md5_hex(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_one(s3, bucket_name: str, local_file: Path, key: str) -> None:
    s3.upload_file(str(local_file), bucket_name, key)
    print(f"  uploaded: {local_file} -> gs://{bucket_name}/{key}")


def do_copy(s3, local_path: Path, bucket_name: str, prefix: str, parallel: bool) -> None:
    if local_path.is_file():
        key = f"{prefix}/{local_path.name}" if prefix else local_path.name
        upload_one(s3, bucket_name, local_path, key)
        return

    files = [p for p in local_path.rglob("*") if p.is_file()]
    base_name = local_path.name

    def dest_key(f: Path) -> str:
        rel = f.relative_to(local_path).as_posix()
        parts = [p for p in [prefix, base_name, rel] if p]
        return "/".join(parts)

    if parallel:
        with ThreadPoolExecutor() as executor:
            list(executor.map(lambda f: upload_one(s3, bucket_name, f, dest_key(f)), files))
    else:
        for f in files:
            upload_one(s3, bucket_name, f, dest_key(f))


def list_remote_objects(s3, bucket_name: str, prefix: str) -> dict[str, str]:
    """Return {relative_path: etag_hex} for objects under prefix."""
    remote: dict[str, str] = {}
    list_prefix = f"{prefix}/" if prefix else ""
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket_name, Prefix=list_prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(list_prefix):] if list_prefix else obj["Key"]
            if rel:
                remote[rel] = obj["ETag"].strip('"')
    return remote


def do_sync(s3, local_path: Path, bucket_name: str, prefix: str, parallel: bool, delete_extra: bool) -> None:
    if not local_path.is_dir():
        fail("sync mode requires LOCAL_PATH to be a directory")

    remote_objects = list_remote_objects(s3, bucket_name, prefix)
    local_files = {
        str(p.relative_to(local_path)).replace(os.sep, "/"): p
        for p in local_path.rglob("*")
        if p.is_file()
    }

    to_upload: list[tuple[Path, str]] = []
    for rel, f in local_files.items():
        key = f"{prefix}/{rel}" if prefix else rel
        remote_etag = remote_objects.get(rel)
        # Multipart-uploaded objects have a "-N" suffixed ETag that isn't a
        # plain MD5; treat those as always needing a re-check via re-upload.
        if remote_etag is None or ("-" not in remote_etag and remote_etag != local_md5_hex(f)):
            to_upload.append((f, key))

    if parallel:
        with ThreadPoolExecutor() as executor:
            list(executor.map(lambda item: upload_one(s3, bucket_name, item[0], item[1]), to_upload))
    else:
        for f, key in to_upload:
            upload_one(s3, bucket_name, f, key)

    extras = set(remote_objects) - set(local_files)
    if extras and not delete_extra:
        print(f"\nNote: {len(extras)} object(s) exist in the bucket but not locally (not deleted).")
        print("Set DELETE_EXTRA=true in .env to remove them during sync.")
    elif extras and delete_extra:
        for rel in extras:
            key = f"{prefix}/{rel}" if prefix else rel
            s3.delete_object(Bucket=bucket_name, Key=key)
            print(f"  deleted: gs://{bucket_name}/{key}")

    print(f"\n{len(to_upload)} file(s) uploaded, {len(local_files) - len(to_upload)} already up to date.")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    env_path = Path(sys.argv[1]) if len(sys.argv) > 1 else script_dir / ".env"

    if not env_path.is_file():
        fail(
            f"env file not found at {env_path}\n"
            "Copy .env.example to .env and fill in your values first."
        )

    env = parse_env_file(env_path)

    local_path_str = env.get("LOCAL_PATH") or fail(f"LOCAL_PATH must be set in {env_path}")
    gcs_bucket = env.get("GCS_BUCKET") or fail(f"GCS_BUCKET must be set in {env_path}")
    access_key = env.get("GCS_ACCESS_KEY_ID") or fail(f"GCS_ACCESS_KEY_ID must be set in {env_path}")
    secret_key = env.get("GCS_SECRET_ACCESS_KEY") or fail(f"GCS_SECRET_ACCESS_KEY must be set in {env_path}")
    endpoint_url = env.get("GCS_ENDPOINT_URL", "https://storage.googleapis.com")
    mode = env.get("MODE", "copy")
    parallel = env.get("PARALLEL", "true").lower() == "true"
    delete_extra = env.get("DELETE_EXTRA", "false").lower() == "true"

    local_path = Path(local_path_str)
    if not local_path.exists():
        fail(f"LOCAL_PATH does not exist: {local_path}")

    bucket_name, prefix = parse_bucket_uri(gcs_bucket)
    dest_display = f"gs://{bucket_name}/{prefix}" if prefix else f"gs://{bucket_name}"

    print(f"Local path: {local_path}")
    if not confirm("Is the local path correct?"):
        print("Aborted. Update LOCAL_PATH in your .env and try again.")
        sys.exit(1)

    print(f"\nBucket path: {dest_display}")
    if not confirm("Is the bucket path correct?"):
        print("Aborted. Update GCS_BUCKET in your .env and try again.")
        sys.exit(1)

    print("\nPlease confirm both:")
    print(f"  Local path:  {local_path}")
    print(f"  Bucket path: {dest_display}")
    if not confirm("Proceed with upload?"):
        print("Aborted.")
        sys.exit(1)

    print()
    print(f"Mode:     {mode}")
    print(f"Source:   {local_path}")
    print(f"Dest:     {dest_display}")
    print(f"Endpoint: {endpoint_url}")
    print()

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            region_name="auto",
            signature_version="s3v4",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            s3={"addressing_style": "virtual"},
        ),
    )

    if mode == "copy":
        do_copy(s3, local_path, bucket_name, prefix, parallel)
    elif mode == "sync":
        do_sync(s3, local_path, bucket_name, prefix, parallel, delete_extra)
    else:
        fail(f"MODE must be 'copy' or 'sync' (got: {mode})")

    print("\nDone.")


if __name__ == "__main__":
    main()
