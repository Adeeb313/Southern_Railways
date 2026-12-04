#!/usr/bin/env python3
"""GCS Object Renamer - Production-Quality Naming Standard Enforcer.

This script renames Google Cloud Storage objects to comply with company
naming standards via server-side copy, size verification, and source deletion.

Authentication:
    1. Primary: Application Default Credentials (ADC) via `google-cloud-storage`
       Run: gcloud auth application-default login
    2. Automatic Fallback: GCS S3-compatible HMAC credentials via .env
       (GCS_ACCESS_KEY_ID & GCS_SECRET_ACCESS_KEY in .env)

Usage Examples:
    # 1. Dry run on first 10 files (default is dry-run, no changes made)
    python rename_gcs.py --bucket aispry-project --prefix 2026_Sep_SCR_OHE_Measurement/ --limit 10

    # 2. Full dry-run across all objects
    python rename_gcs.py --bucket aispry-project --prefix 2026_Sep_SCR_OHE_Measurement/

    # 3. Execute renaming with 8 parallel workers after reviewing rename_map.csv
    python rename_gcs.py --bucket aispry-project --prefix 2026_Sep_SCR_OHE_Measurement/ --execute --workers 8
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import re
import sys
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# Optional imports for both backends
try:
    from google.cloud import storage
    from google.cloud.exceptions import GoogleCloudError, NotFound
    from google.auth.exceptions import DefaultCredentialsError
    HAS_GOOGLE_CLOUD = True
except ImportError:
    HAS_GOOGLE_CLOUD = False

try:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False


# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Folder name mappings (segment-by-segment)
FOLDER_MAPPINGS: dict[str, str] = {
    "2026_Sep_SCR_OHE_Measurement": "2026-09_scr_ohe_measurement",
    "Label_studio_frames": "label_studio_frames",
    "Label_studio_bridge": "bridge",
    "Label_studio_crossover": "crossover",
    "Label_studio_mast": "mast",
    "Label_studio_multiple": "multiple",
    "Label_studio_negative": "no_object",
    "Label_studio_normal": "normal",
    "SCR_data_collection": "raw_videos",
}

# Direction code expansion (set EXPAND_DIRECTION = False to keep lowercase codes like 'dn', 'up')
EXPAND_DIRECTION: bool = False
DIRECTION_MAPPINGS: dict[str, str] = {
    "DN": "down",
    "UP": "up",
}

# Regex to parse legacy filename format
# Example: video_01_24_MAS-AJJ_DN_fast_line-19_Dec_2025_02_43_28_PM_t000505000ms_f001011.jpg
LEGACY_FILENAME_REGEX = re.compile(
    r"^(?P<video>video(?:_\d+)+)"
    r"_(?P<section>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)"
    r"_(?P<direction>[A-Za-z]+)"
    r"_(?P<line>.+?)"
    r"-(?P<datetime>\d{1,2}_[A-Za-z]{3}_\d{4}_\d{1,2}_\d{2}_\d{2}_(?:AM|PM|am|pm))"
    r"_(?P<offset>t\d+ms)"
    r"_(?P<frame>f\d+)"
    r"(?P<ext>\.[a-zA-Z0-9]+)$"
)

# Regex to detect already-standardized filenames
# Example: video__01__24__mas__ajj__dn__fast__line__20251219T144328__t000505000ms__f001011.jpg
STANDARDIZED_FILENAME_REGEX = re.compile(
    r"^video(?:__[a-z0-9]+)+__\d{8}T\d{6}__t\d+ms__f\d+\.[a-z0-9]+$"
)

# Date/Time format for legacy filename
LEGACY_DATETIME_FORMAT = "%d_%b_%Y_%I_%M_%S_%p"

# Output CSV paths
RENAME_MAP_FILE = Path("rename_map.csv")
SKIPPED_FILES_FILE = Path("skipped_files.csv")
MANIFEST_FILE = Path("manifest.csv")

# Retry settings for transient GCS errors
MAX_RETRIES = 5
BASE_RETRY_DELAY = 1.0  # seconds


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

@dataclass
class ObjectInfo:
    name: str
    size: int


@dataclass
class ParsedMetadata:
    video: str
    section: str
    direction: str
    line: str
    datetime_iso: str
    video_offset: str
    frame: str
    ext: str
    video_offset_ms: int
    frame_number: int


@dataclass
class RenamePlan:
    old_path: str
    new_path: str
    size: int
    class_name: str
    metadata: Optional[ParsedMetadata]
    status: str = "planned"
    error_message: str = ""


# ==============================================================================
# LOGGING SETUP
# ==============================================================================

def setup_logging(verbose: bool = False) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("rename_gcs")


# ==============================================================================
# STORAGE BACKEND ABSTRACTION
# ==============================================================================

class StorageBackend(ABC):
    """Abstract interface for Google Cloud Storage operations."""

    @abstractmethod
    def list_objects(self, prefix: str) -> Any:
        """Yield objects starting with prefix."""
        pass


class GoogleCloudSDKBackend(StorageBackend):
    """Backend using the official google-cloud-storage SDK (OAuth2 / ADC)."""

    def __init__(self, bucket_name: str, logger: logging.Logger):
        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket_name)
        if not self.bucket.exists():
            raise RuntimeError(f"GCS bucket '{bucket_name}' not found or not accessible.")
        self.logger = logger
        self.logger.info("Authenticated via Google Cloud Application Default Credentials (ADC).")

    def list_objects(self, prefix: str) -> Any:
        blobs = self.client.list_blobs(self.bucket, prefix=prefix)
        for b in blobs:
            yield ObjectInfo(name=b.name, size=b.size or 0)

    def get_object_info(self, key: str) -> Optional[ObjectInfo]:
        blob = self.bucket.get_blob(key)
        if blob and blob.exists():
            return ObjectInfo(name=blob.name, size=blob.size or 0)
        return None

    def copy_object(self, source_key: str, dest_key: str) -> None:
        source_blob = self.bucket.get_blob(source_key)
        if not source_blob:
            raise NotFound(f"Source object '{source_key}' not found.")
        self.bucket.copy_blob(source_blob, self.bucket, dest_key)

    def delete_object(self, key: str) -> None:
        blob = self.bucket.get_blob(key)
        if blob and blob.exists():
            blob.delete()


class Boto3HMACBackend(StorageBackend):
    """Backend using Boto3 with S3-interoperability HMAC keys from .env."""

    def __init__(
        self,
        bucket_name: str,
        access_key: str,
        secret_key: str,
        endpoint_url: str,
        logger: logging.Logger,
    ):
        self.bucket_name = bucket_name
        self.logger = logger
        self.s3 = boto3.client(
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
        # Test connection
        self.s3.head_bucket(Bucket=self.bucket_name)
        self.logger.info("Authenticated via GCS S3-interoperability HMAC keys from .env.")

    def list_objects(self, prefix: str) -> Any:
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            for obj in page.get("Contents", []):
                yield ObjectInfo(name=obj["Key"], size=obj["Size"])

    def get_object_info(self, key: str) -> Optional[ObjectInfo]:
        try:
            res = self.s3.head_object(Bucket=self.bucket_name, Key=key)
            return ObjectInfo(name=key, size=res["ContentLength"])
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    def copy_object(self, source_key: str, dest_key: str) -> None:
        copy_source = f"{self.bucket_name}/{source_key}"
        self.s3.copy_object(
            Bucket=self.bucket_name,
            CopySource=copy_source,
            Key=dest_key,
        )

    def delete_object(self, key: str) -> None:
        self.s3.delete_object(Bucket=self.bucket_name, Key=key)


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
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


def create_storage_backend(bucket_name: str, logger: logging.Logger) -> StorageBackend:
    """Initialize storage backend using ADC, or automatically fallback to .env HMAC keys."""
    # 1. Try Application Default Credentials first
    if HAS_GOOGLE_CLOUD:
        try:
            backend = GoogleCloudSDKBackend(bucket_name, logger)
            return backend
        except (DefaultCredentialsError, Exception) as exc:
            logger.warning(f"ADC login not available ({exc}). Checking for fallback credentials in .env...")

    # 2. Try HMAC keys from .env
    env_path = Path(".env")
    env = parse_env_file(env_path)
    access_key = env.get("GCS_ACCESS_KEY_ID")
    secret_key = env.get("GCS_SECRET_ACCESS_KEY")
    endpoint_url = env.get("GCS_ENDPOINT_URL", "https://storage.googleapis.com")

    if access_key and secret_key and HAS_BOTO3:
        try:
            backend = Boto3HMACBackend(
                bucket_name=bucket_name,
                access_key=access_key,
                secret_key=secret_key,
                endpoint_url=endpoint_url,
                logger=logger,
            )
            return backend
        except Exception as exc:
            logger.error(f"Failed to authenticate with HMAC keys from .env: {exc}")

    # If neither worked, provide clear instructions
    logger.critical(
        "\nNo valid Google Cloud credentials found.\n"
        "Please do one of the following:\n"
        "  1. Run: gcloud auth application-default login\n"
        "  2. Or add your GCS HMAC keys to .env (GCS_ACCESS_KEY_ID & GCS_SECRET_ACCESS_KEY)\n"
    )
    sys.exit(1)


# ==============================================================================
# PATH & FILENAME TRANSFORMATION LOGIC
# ==============================================================================

def transform_folder_path(folder_path: str) -> tuple[str, str]:
    """Map folder path segments according to FOLDER_MAPPINGS."""
    if not folder_path:
        return "", ""

    segments = folder_path.strip("/").split("/")
    new_segments: list[str] = []

    for seg in segments:
        if seg in FOLDER_MAPPINGS:
            new_segments.append(FOLDER_MAPPINGS[seg])
        else:
            normalized = seg.lower().replace("_", "-")
            normalized = re.sub(r"[^a-z0-9-]", "-", normalized)
            normalized = re.sub(r"-+", "-", normalized).strip("-")
            new_segments.append(normalized or seg.lower())

    class_name = new_segments[-1] if new_segments else ""
    return "/".join(new_segments), class_name


def parse_and_transform_filename(filename: str) -> tuple[Optional[str], Optional[ParsedMetadata], str]:
    """Parse legacy filename and transform to company naming standard."""
    if STANDARDIZED_FILENAME_REGEX.match(filename):
        return None, None, "File already conforms to target naming standard"

    match = LEGACY_FILENAME_REGEX.match(filename)
    if not match:
        return None, None, f"Filename does not match legacy pattern: '{filename}'"

    groups = match.groupdict()

    # 1. Video: lowercase, replace internal delimiters with double underscores
    # video_01_24 -> video__01__24
    video = re.sub(r"[-_]+", "__", groups["video"].lower())

    # 2. Section: lowercase, replace internal delimiters with double underscores
    # MAS-AJJ -> mas__ajj
    section = re.sub(r"[-_]+", "__", groups["section"].lower())

    # 3. Direction: expand if enabled, otherwise lowercase
    # DN -> dn (or down if EXPAND_DIRECTION=True)
    dir_code = groups["direction"]
    if EXPAND_DIRECTION:
        direction = DIRECTION_MAPPINGS.get(dir_code.upper(), dir_code.lower())
    else:
        direction = dir_code.lower()

    # 4. Line: lowercase, replace internal delimiters with double underscores
    # fast_line -> fast__line
    line = re.sub(r"[-_]+", "__", groups["line"].lower())

    # 5. Datetime: convert legacy 12h to ISO 24h YYYYMMDDTHHMMSS
    dt_str = groups["datetime"]
    try:
        dt = datetime.strptime(dt_str, LEGACY_DATETIME_FORMAT)
        datetime_iso = dt.strftime("%Y%m%dT%H%M%S")
    except ValueError as e:
        return None, None, f"Failed to parse datetime '{dt_str}': {e}"

    # 6. Offset: lowercased (e.g. t000505000ms)
    offset = groups["offset"].lower()
    offset_num_match = re.search(r"\d+", offset)
    video_offset_ms = int(offset_num_match.group()) if offset_num_match else 0

    # 7. Frame: lowercased (e.g. f001011)
    frame = groups["frame"].lower()
    frame_num_match = re.search(r"\d+", frame)
    frame_number = int(frame_num_match.group()) if frame_num_match else 0

    # 8. Extension: lowercase
    ext = groups["ext"].lower()

    # Standardized filename:
    # video__01__24__mas__ajj__dn__fast__line__20251219T144328__t000505000ms__f001011.jpg
    new_filename = f"{video}__{section}__{direction}__{line}__{datetime_iso}__{offset}__{frame}{ext}"

    metadata = ParsedMetadata(
        video=video,
        section=section,
        direction=direction,
        line=line,
        datetime_iso=datetime_iso,
        video_offset=offset,
        frame=frame,
        ext=ext,
        video_offset_ms=video_offset_ms,
        frame_number=frame_number,
    )

    return new_filename, metadata, ""


def compute_target_path(old_path: str) -> tuple[Optional[str], Optional[ParsedMetadata], str, str]:
    """Compute new path for a GCS object key."""
    if old_path.endswith("/"):
        return None, None, "", "Directory placeholder object"

    parts = old_path.split("/")
    if len(parts) == 1:
        folder_path = ""
        filename = parts[0]
    else:
        folder_path = "/".join(parts[:-1])
        filename = parts[-1]

    new_folder, class_name = transform_folder_path(folder_path)
    new_filename, metadata, skip_reason = parse_and_transform_filename(filename)

    if skip_reason:
        return None, None, "", skip_reason

    new_path = f"{new_folder}/{new_filename}" if new_folder else new_filename
    return new_path, metadata, class_name, ""


# ==============================================================================
# RETRY & EXECUTION HELPERS
# ==============================================================================

def execute_with_retry(fn, *args, **kwargs) -> Any:
    """Execute a callable with exponential backoff and jitter for transient errors."""
    delay = BASE_RETRY_DELAY
    last_exc = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            status_code = getattr(exc, "code", None)
            if status_code and 400 <= status_code < 500 and status_code != 429:
                raise exc

            if attempt == MAX_RETRIES:
                raise exc

            jitter = random.uniform(0.1, 0.5)
            time.sleep(delay + jitter)
            delay *= 2

    if last_exc:
        raise last_exc


def execute_rename_operation(
    backend: StorageBackend,
    plan: RenamePlan,
    logger: logging.Logger,
) -> RenamePlan:
    """Safely execute copy-verify-delete for a single plan."""
    old_key = plan.old_path
    new_key = plan.new_path

    try:
        source_info = backend.get_object_info(old_key)
        if not source_info:
            # Source no longer exists; check if destination already exists (idempotent recovery)
            dest_info = backend.get_object_info(new_key)
            if dest_info:
                plan.status = "renamed"
                return plan
            plan.status = "error"
            plan.error_message = "Source object does not exist"
            return plan

        # 1. Never Overwrite Safety Rule
        dest_info = backend.get_object_info(new_key)
        if dest_info:
            if dest_info.size == source_info.size:
                logger.info(f"Destination already exists with matching size. Deleting old: {old_key}")
                execute_with_retry(backend.delete_object, old_key)
                plan.status = "renamed"
                return plan
            else:
                plan.status = "conflict"
                plan.error_message = (
                    f"Destination exists with differing size ({dest_info.size} vs {source_info.size} bytes). Skipping to prevent overwrite."
                )
                return plan

        # 2. Server-side copy
        execute_with_retry(backend.copy_object, old_key, new_key)

        # 3. Verify destination exists and size matches
        dest_info = execute_with_retry(backend.get_object_info, new_key)
        if not dest_info:
            raise RuntimeError(f"Verification failed: Destination object '{new_key}' not found after copy.")

        if dest_info.size != source_info.size:
            raise RuntimeError(
                f"Verification failed: Size mismatch. Source={source_info.size}, Dest={dest_info.size}"
            )

        # 4. Delete source object
        execute_with_retry(backend.delete_object, old_key)
        plan.status = "renamed"
        return plan

    except Exception as exc:
        logger.error(f"Error renaming '{old_key}' -> '{new_key}': {exc}")
        plan.status = "error"
        plan.error_message = str(exc)
        return plan


# ==============================================================================
# MAIN WORKFLOW
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Production-quality GCS object renamer with safety checks, verification, and manifest generation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--bucket", required=True, help="Google Cloud Storage bucket name")
    parser.add_argument("--prefix", required=True, help="Object prefix/path to scan")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Simulate rename operations without modifying GCS (Default mode)",
    )
    mode_group.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Execute actual copy-verify-delete operations in GCS",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process at most N matching objects")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker threads for parallel execution")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging")

    args = parser.parse_args()
    is_dry_run = not args.execute
    logger = setup_logging(args.verbose)

    mode_str = "DRY-RUN (Simulated)" if is_dry_run else "EXECUTE (Live Changes)"
    logger.info("=" * 70)
    logger.info(f"GCS Naming Standard Enforcer")
    logger.info(f"Mode:    {mode_str}")
    logger.info(f"Bucket:  {args.bucket}")
    logger.info(f"Prefix:  {args.prefix}")
    logger.info(f"Workers: {args.workers}")
    if args.limit:
        logger.info(f"Limit:   {args.limit} objects")
    logger.info("=" * 70)

    # 1. Initialize Storage Backend (ADC with automatic .env HMAC fallback)
    backend = create_storage_backend(args.bucket, logger)

    # 2. Scan objects under prefix
    logger.info(f"Scanning objects under 'gs://{args.bucket}/{args.prefix}'...")
    prefix = args.prefix.lstrip("/")
    objects = backend.list_objects(prefix=prefix)

    plans: list[RenamePlan] = []
    skipped_records: list[tuple[str, str]] = []

    count = 0
    for obj in objects:
        old_path = obj.name
        new_path, metadata, class_name, skip_reason = compute_target_path(old_path)

        if skip_reason:
            skipped_records.append((old_path, skip_reason))
            continue

        if old_path == new_path:
            skipped_records.append((old_path, "Already matches target path"))
            continue

        plans.append(
            RenamePlan(
                old_path=old_path,
                new_path=new_path,
                size=obj.size,
                class_name=class_name,
                metadata=metadata,
                status="planned",
            )
        )

        count += 1
        if args.limit and count >= args.limit:
            logger.info(f"Reached object limit of {args.limit}.")
            break

    logger.info(f"Scan complete. Found {len(plans)} objects to rename, {len(skipped_records)} skipped.")

    # 3. Safety Requirement: Detect collision in advance
    logger.info("Checking for naming collisions...")
    new_path_to_old_paths: dict[str, list[str]] = {}
    for p in plans:
        new_path_to_old_paths.setdefault(p.new_path, []).append(p.old_path)

    collisions = {np: ops for np, ops in new_path_to_old_paths.items() if len(ops) > 1}
    if collisions:
        logger.critical(f"FATAL: Detected {len(collisions)} collision(s)! Multiple files map to the same target name:")
        for target, sources in list(collisions.items())[:10]:
            logger.critical(f"  Target: {target}")
            for s in sources:
                logger.critical(f"    <- Source: {s}")
        if len(collisions) > 10:
            logger.critical(f"  ... and {len(collisions) - 10} more.")

        for target, sources in collisions.items():
            for s in sources:
                skipped_records.append((s, f"Collision: multiple files map to '{target}'"))

        with open(SKIPPED_FILES_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "reason"])
            writer.writerows(skipped_records)

        logger.critical("Aborting execution to protect data integrity. Review skipped_files.csv.")
        sys.exit(1)

    logger.info("Collision check passed: 0 collisions found.")

    # 4. Process renames (Dry-run or Execute)
    final_plans: list[RenamePlan] = []

    if is_dry_run:
        logger.info("Executing in DRY-RUN mode. No files will be modified in GCS.")
        for p in plans:
            p.status = "planned"
            final_plans.append(p)
    else:
        logger.info(f"Executing LIVE renames with {args.workers} workers...")
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_plan = {
                executor.submit(execute_rename_operation, backend, plan, logger): plan
                for plan in plans
            }

            completed_count = 0
            for future in as_completed(future_to_plan):
                res = future.result()
                final_plans.append(res)
                completed_count += 1
                if completed_count % 50 == 0 or completed_count == len(plans):
                    logger.info(f"Progress: {completed_count}/{len(plans)} processed...")

    # 5. Write Outputs
    logger.info("Writing output reports...")

    # Output 1: rename_map.csv
    with open(RENAME_MAP_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["old_path", "new_path", "status", "error_message"])
        for p in final_plans:
            writer.writerow([p.old_path, p.new_path, p.status, p.error_message])

    # Output 2: skipped_files.csv
    with open(SKIPPED_FILES_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "reason"])
        writer.writerows(skipped_records)

    # Output 3: manifest.csv
    with open(MANIFEST_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "new_path",
            "class",
            "video",
            "section",
            "direction",
            "line",
            "datetime_iso",
            "video_offset_ms",
            "frame_number",
        ])
        for p in final_plans:
            if p.metadata and p.status in ("planned", "renamed"):
                m = p.metadata
                writer.writerow([
                    p.new_path,
                    p.class_name,
                    m.video,
                    m.section,
                    m.direction,
                    m.line,
                    m.datetime_iso,
                    m.video_offset_ms,
                    m.frame_number,
                ])

    # 6. Console Summary
    renamed_count = sum(1 for p in final_plans if p.status == "renamed")
    planned_count = sum(1 for p in final_plans if p.status == "planned")
    conflict_count = sum(1 for p in final_plans if p.status == "conflict")
    error_count = sum(1 for p in final_plans if p.status == "error")
    skipped_count = len(skipped_records)
    total_objects = len(final_plans) + skipped_count

    print("\n" + "=" * 50)
    print("           RENAME EXECUTION SUMMARY")
    print("=" * 50)
    print(f"Mode:       {mode_str}")
    print(f"Total:      {total_objects}")
    if is_dry_run:
        print(f"Planned:    {planned_count}")
    else:
        print(f"Renamed:    {renamed_count}")
    print(f"Skipped:    {skipped_count}")
    print(f"Conflicts:  {conflict_count}")
    print(f"Errors:     {error_count}")
    print("=" * 50)
    print(f"Reports Generated:")
    print(f"  - Rename Map:    {RENAME_MAP_FILE.resolve()}")
    print(f"  - Skipped Files: {SKIPPED_FILES_FILE.resolve()}")
    print(f"  - Manifest:      {MANIFEST_FILE.resolve()}")
    print("=" * 50 + "\n")

    if is_dry_run and planned_count > 0:
        print("NEXT STEPS:")
        print("1. Review 'rename_map.csv' and 'skipped_files.csv' to verify transformations.")
        print("2. When ready, execute live changes with:")
        print(f"   python rename_gcs.py --bucket {args.bucket} --prefix {args.prefix} --execute\n")


if __name__ == "__main__":
    main()
