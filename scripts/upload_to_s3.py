"""Administrative CLI to upload the WasteWise AI dataset and model artifacts to private Amazon S3."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.storage import (  # noqa: E402
    _artifact_s3_key,
    _artifact_specs,
    check_bucket_privacy,
    get_s3_client,
    get_s3_settings,
)
from utils.config import ALLOWED_EXTENSIONS, CATEGORIES, DATA_DIR  # noqa: E402


def _object_matches_local(client, bucket: str, key: str, local_path: Path) -> bool:
    try:
        head = client.head_object(Bucket=bucket, Key=key)
        return int(head.get("ContentLength", -1)) == local_path.stat().st_size
    except Exception:
        return False


def upload_dataset(data_dir: Path, force: bool = False) -> tuple[int, int]:
    """Upload the 6 waste category folders and license file without modifying original images."""
    cfg = get_s3_settings()
    client = get_s3_client()
    bucket = cfg["bucket"]
    prefix = cfg["dataset_prefix"]

    uploaded = 0
    skipped = 0

    for cat in CATEGORIES:
        cat_dir = data_dir / cat
        if not cat_dir.exists() or not cat_dir.is_dir():
            raise FileNotFoundError(f"Missing dataset category directory: {cat_dir}")
        files = sorted(
            p for p in cat_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        )
        for img_path in files:
            key = f"{prefix}/{cat}/{img_path.name}" if prefix else f"{cat}/{img_path.name}"
            if not force and _object_matches_local(client, bucket, key, img_path):
                skipped += 1
                continue
            client.upload_file(str(img_path), bucket, key)
            uploaded += 1
        print(f"Category '{cat}': {len(files)} files verified under s3://{bucket}/{prefix}/{cat}/", flush=True)

    license_file = data_dir / "LICENSE_TRASHNET.txt"
    if license_file.exists() and license_file.is_file():
        license_key = f"{prefix}/LICENSE_TRASHNET.txt" if prefix else "LICENSE_TRASHNET.txt"
        if force or not _object_matches_local(client, bucket, license_key, license_file):
            client.upload_file(str(license_file), bucket, license_key)
            uploaded += 1
        else:
            skipped += 1

    return uploaded, skipped


def upload_artifacts(force: bool = False) -> tuple[int, int]:
    """Upload existing trained model checkpoint, metrics, and plots to the S3 artifacts prefix."""
    cfg = get_s3_settings()
    client = get_s3_client()
    bucket = cfg["bucket"]
    artifacts_prefix = cfg["artifacts_prefix"]

    uploaded = 0
    skipped = 0
    for local_path, rel_suffix in _artifact_specs():
        if not local_path.exists() or not local_path.is_file():
            continue
        key = _artifact_s3_key(rel_suffix, artifacts_prefix)
        if not force and _object_matches_local(client, bucket, key, local_path):
            skipped += 1
            continue
        client.upload_file(str(local_path), bucket, key)
        uploaded += 1
        print(f"Artifact uploaded: s3://{bucket}/{key}", flush=True)
    return uploaded, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload WasteWise AI dataset and artifacts to private Amazon S3.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--force", action="store_true", help="Re-upload files even if matching size already exists in S3")
    parser.add_argument("--dataset-only", action="store_true", help="Upload dataset files only")
    parser.add_argument("--artifacts-only", action="store_true", help="Upload model/evaluation artifacts only")
    parser.add_argument(
        "--enforce-private",
        action="store_true",
        help="Ensure S3 Block Public Access is enabled on the bucket before uploading",
    )
    args = parser.parse_args()

    cfg = get_s3_settings()
    if not cfg["bucket"]:
        raise SystemExit("S3_BUCKET_NAME environment variable must be set before uploading.")

    client = get_s3_client()
    if args.enforce_private:
        client.put_public_access_block(
            Bucket=cfg["bucket"],
            PublicAccessBlockConfiguration={
                "BlockPublicAcls": True,
                "IgnorePublicAcls": True,
                "BlockPublicPolicy": True,
                "RestrictPublicBuckets": True,
            },
        )

    privacy = check_bucket_privacy(cfg["bucket"])
    if not privacy["private"]:
        raise SystemExit(
            f"Refusing upload: S3 bucket '{cfg['bucket']}' does not have all 4 Block Public Access settings enabled."
        )

    if not args.artifacts_only:
        up_ds, skip_ds = upload_dataset(args.data_dir, force=args.force)
        print(f"Dataset upload summary: uploaded={up_ds}, skipped_existing={skip_ds}")

    if not args.dataset_only:
        up_art, skip_art = upload_artifacts(force=args.force)
        print(f"Artifacts upload summary: uploaded={up_art}, skipped_existing={skip_art}")


if __name__ == "__main__":
    main()
