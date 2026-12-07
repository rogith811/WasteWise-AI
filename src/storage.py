"""Amazon S3 storage adapter with read-only dataset caching and persistent model artifact sync."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import re
import threading
import time
from typing import Any

from utils.config import (
    ALLOWED_EXTENSIONS,
    BEST_MODEL_PATH,
    CATEGORIES,
    CLASS_TO_IDX,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DATA_DIR,
    DISPLAY_NAMES,
    EVALUATION_METRICS_PATH,
    LAST_CHECKPOINT_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    S3_CACHE_DIR,
    TRAINING_HISTORY_PATH,
    TRAINING_LOSS_PLOT_PATH,
    VALIDATION_LOSS_PLOT_PATH,
)

try:
    import boto3
    from botocore.config import Config as BotoConfig
    from botocore.exceptions import (
        BotoCoreError,
        ClientError,
        ConnectTimeoutError,
        EndpointConnectionError,
        NoCredentialsError,
        PartialCredentialsError,
        ReadTimeoutError,
    )

    BOTO3_AVAILABLE = True
except ImportError:  # pragma: no cover - handled cleanly if boto3 is not installed
    boto3 = None  # type: ignore[assignment]
    BotoConfig = None  # type: ignore[assignment]
    BotoCoreError = Exception  # type: ignore[assignment, misc]
    ClientError = Exception  # type: ignore[assignment, misc]
    ConnectTimeoutError = Exception  # type: ignore[assignment, misc]
    EndpointConnectionError = Exception  # type: ignore[assignment, misc]
    NoCredentialsError = Exception  # type: ignore[assignment, misc]
    PartialCredentialsError = Exception  # type: ignore[assignment, misc]
    ReadTimeoutError = Exception  # type: ignore[assignment, misc]
    BOTO3_AVAILABLE = False


class S3StorageError(RuntimeError):
    """Sanitized storage error that never leaks AWS credentials or secret keys."""


_LOCK = threading.RLock()
_FILE_LOCKS: dict[str, threading.Lock] = {}
_S3_KEY_INDEX: dict[str, tuple[str, str, int]] = {}
_S3_LISTING_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_CLIENT_CACHE: dict[tuple[str, str, str, int, int], Any] = {}
_LAST_ARTIFACT_SYNC_ERROR: str | None = None
_ARTIFACTS_SYNCED_ONCE = False


def get_s3_settings() -> dict[str, Any]:
    """Read current S3 configuration dynamically from environment variables."""
    bucket = os.environ.get("S3_BUCKET_NAME", "").strip()
    dataset_prefix = os.environ.get("S3_DATASET_PREFIX", "dataset").strip().strip("/")
    artifacts_prefix = os.environ.get("S3_ARTIFACTS_PREFIX", "artifacts").strip().strip("/")
    region = os.environ.get("AWS_REGION", "us-east-1").strip() or "us-east-1"
    access_key = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
    storage_backend = os.environ.get("STORAGE_BACKEND", "auto").strip().lower() or "auto"
    sync_artifacts = os.environ.get("S3_SYNC_ARTIFACTS", "true").strip().lower() in ("1", "true", "yes", "on")
    allow_artifact_upload = os.environ.get("S3_ALLOW_ARTIFACT_UPLOAD", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    cache_ttl = int(os.environ.get("S3_CACHE_TTL_SECONDS", "300"))
    connect_timeout = int(os.environ.get("S3_CONNECT_TIMEOUT", "10"))
    read_timeout = int(os.environ.get("S3_READ_TIMEOUT", "30"))
    cache_dir_raw = os.environ.get("S3_CACHE_DIR", "").strip()
    cache_dir = Path(cache_dir_raw) if cache_dir_raw else S3_CACHE_DIR

    return {
        "bucket": bucket,
        "dataset_prefix": dataset_prefix,
        "artifacts_prefix": artifacts_prefix,
        "region": region,
        "access_key": access_key,
        "secret_key": secret_key,
        "storage_backend": storage_backend,
        "sync_artifacts": sync_artifacts,
        "allow_artifact_upload": allow_artifact_upload,
        "cache_ttl": max(0, cache_ttl),
        "connect_timeout": max(1, connect_timeout),
        "read_timeout": max(1, read_timeout),
        "cache_dir": cache_dir,
    }


def is_s3_uri(source: str | Path | None) -> bool:
    """Return True if source uses the s3:// scheme."""
    if source is None:
        return False
    return str(source).strip().lower().startswith("s3://")


def is_s3_enabled() -> bool:
    """Return True when S3 cloud storage should be used as the active backend."""
    cfg = get_s3_settings()
    if cfg["storage_backend"] == "local":
        return False
    if cfg["storage_backend"] == "s3":
        return True
    return bool(cfg["bucket"])


def get_default_dataset_source() -> str:
    """Return the default dataset URI (S3 when configured, else local DATA_DIR)."""
    cfg = get_s3_settings()
    if is_s3_enabled() and cfg["bucket"]:
        if cfg["dataset_prefix"]:
            return f"s3://{cfg['bucket']}/{cfg['dataset_prefix']}"
        return f"s3://{cfg['bucket']}"
    return str(DATA_DIR)


def _sanitize_error_text(text: str) -> str:
    """Redact potential AWS key material from error strings before returning to callers/UI."""
    cfg = get_s3_settings()
    sanitized = str(text)
    for secret in (cfg["access_key"], cfg["secret_key"]):
        if secret and len(secret) >= 4:
            sanitized = sanitized.replace(secret, "***REDACTED***")
    sanitized = re.sub(r"AKIA[0-9A-Z]{12,}", "AKIA***REDACTED***", sanitized)
    return sanitized


def _translate_boto_error(exc: Exception, operation: str, bucket: str = "") -> S3StorageError:
    """Convert raw boto3/botocore exceptions into safe, actionable messages."""
    if isinstance(exc, S3StorageError):
        return exc
    if isinstance(exc, (NoCredentialsError, PartialCredentialsError)):
        return S3StorageError(
            "AWS credentials are missing or incomplete. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, "
            "and AWS_REGION in environment variables."
        )
    if isinstance(exc, (EndpointConnectionError, ConnectTimeoutError, ReadTimeoutError)):
        return S3StorageError(
            f"Unable to reach Amazon S3 during {operation} (network connection or timeout issue)."
        )
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {}) if hasattr(exc, "response") else {}
        code = str(err.get("Code", ""))
        status_code = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") if hasattr(exc, "response") else None
        if code in ("NoSuchBucket", "404") and operation in ("list dataset", "check bucket", "head bucket"):
            return S3StorageError(f"S3 bucket '{bucket}' was not found or is inaccessible.")
        if code in ("NoSuchKey", "404"):
            return S3StorageError(f"Requested file was not found in S3 during {operation}.")
        if code in ("InvalidAccessKeyId", "SignatureDoesNotMatch", "InvalidToken", "ExpiredToken"):
            return S3StorageError("Invalid or expired AWS credentials for Amazon S3 access.")
        if code in ("AccessDenied", "AllAccessDisabled") or status_code == 403:
            return S3StorageError(
                f"Permission denied while attempting to {operation} on S3 bucket '{bucket}'. "
                "Verify the IAM policy and bucket permissions."
            )
        if code in ("SlowDown", "ServiceUnavailable", "RequestTimeout"):
            return S3StorageError(f"Amazon S3 temporarily unavailable during {operation}. Please retry.")
        safe_msg = _sanitize_error_text(err.get("Message") or str(exc))
        return S3StorageError(f"Amazon S3 error during {operation} ({code or 'ClientError'}): {safe_msg}")
    return S3StorageError(f"Amazon S3 error during {operation}: {_sanitize_error_text(str(exc))}")


def parse_s3_uri(uri: str, enforce_configured_scope: bool = True) -> tuple[str, str]:
    """Parse an s3://bucket/prefix URI and enforce configured bucket/prefix scope."""
    raw = uri.strip()
    if not raw.lower().startswith("s3://"):
        raise S3StorageError(f"Invalid S3 URI '{raw}'. Expected format: s3://<bucket>/<prefix>.")
    remainder = raw[5:].strip("/")
    if not remainder:
        raise S3StorageError("Invalid S3 URI: missing bucket name.")
    parts = remainder.split("/", 1)
    bucket = parts[0].strip()
    prefix = parts[1].strip("/") if len(parts) > 1 else ""

    if enforce_configured_scope:
        cfg = get_s3_settings()
        if cfg["bucket"] and bucket != cfg["bucket"]:
            raise S3StorageError(
                f"Access denied: bucket '{bucket}' does not match configured S3_BUCKET_NAME."
            )
        if cfg["dataset_prefix"]:
            allowed_prefix = cfg["dataset_prefix"]
            if prefix != allowed_prefix and not prefix.startswith(f"{allowed_prefix}/"):
                raise S3StorageError(
                    f"Access denied: prefix '{prefix}' is outside configured S3_DATASET_PREFIX ('{allowed_prefix}')."
                )
    return bucket, prefix


def get_s3_client():
    """Create or return a cached thread-safe Boto3 S3 client configured from env vars."""
    if not BOTO3_AVAILABLE:
        raise S3StorageError("boto3 is not installed. Add boto3 to requirements.txt and install dependencies.")

    cfg = get_s3_settings()
    if not cfg["bucket"]:
        raise S3StorageError("S3_BUCKET_NAME environment variable is not configured.")

    cache_key = (
        cfg["region"],
        cfg["access_key"],
        cfg["secret_key"],
        cfg["connect_timeout"],
        cfg["read_timeout"],
    )
    with _LOCK:
        client = _CLIENT_CACHE.get(cache_key)
        if client is not None:
            return client

        client_kwargs: dict[str, Any] = {
            "service_name": "s3",
            "region_name": cfg["region"],
            "config": BotoConfig(
                connect_timeout=cfg["connect_timeout"],
                read_timeout=cfg["read_timeout"],
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        }
        if cfg["access_key"] and cfg["secret_key"]:
            client_kwargs["aws_access_key_id"] = cfg["access_key"]
            client_kwargs["aws_secret_access_key"] = cfg["secret_key"]
        elif bool(cfg["access_key"]) != bool(cfg["secret_key"]):
            raise S3StorageError(
                "AWS credentials are incomplete: both AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are required."
            )

        client = boto3.client(**client_kwargs)
        _CLIENT_CACHE[cache_key] = client
        return client


def set_s3_client_for_testing(client: Any | None) -> None:
    """Inject or clear a test/mock S3 client without altering production S3 logic."""
    with _LOCK:
        _CLIENT_CACHE.clear()
        if client is not None:
            cfg = get_s3_settings()
            cache_key = (
                cfg["region"],
                cfg["access_key"],
                cfg["secret_key"],
                cfg["connect_timeout"],
                cfg["read_timeout"],
            )
            _CLIENT_CACHE[cache_key] = client


def invalidate_s3_caches() -> None:
    """Clear in-memory S3 listing and client caches."""
    with _LOCK:
        _S3_LISTING_CACHE.clear()
        _S3_KEY_INDEX.clear()
        _CLIENT_CACHE.clear()


def _get_file_lock(path_key: str) -> threading.Lock:
    with _LOCK:
        lock = _FILE_LOCKS.get(path_key)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[path_key] = lock
        return lock


def _build_cache_path(bucket: str, s3_key: str) -> Path:
    cfg = get_s3_settings()
    safe_parts = [p for p in s3_key.split("/") if p and p not in (".", "..")]
    return cfg["cache_dir"] / bucket / Path(*safe_parts)


def is_registered_s3_path(path: str | Path) -> bool:
    """Return True if path corresponds to a known S3-backed dataset cache target."""
    try:
        resolved = str(Path(path).resolve())
    except Exception:
        return False
    with _LOCK:
        return resolved in _S3_KEY_INDEX


def _download_s3_object_to_path(client: Any, bucket: str, key: str, dest_path: Path) -> Path:
    """Atomically download one S3 object into dest_path without modifying S3."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        client.download_file(bucket, key, str(tmp_path))
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise S3StorageError(f"Downloaded S3 object '{key}' is empty.")
        os.replace(str(tmp_path), str(dest_path))
        return dest_path
    except Exception as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise _translate_boto_error(exc, f"download object '{key}'", bucket=bucket) from exc


def ensure_local_dataset_file(path_or_str: str | Path) -> Path:
    """Return a verified local cache Path for an S3-backed dataset image, downloading if needed."""
    path = Path(path_or_str)
    if path.exists() and path.is_file() and path.stat().st_size > 0:
        return path

    resolved = str(path.resolve())
    with _LOCK:
        entry = _S3_KEY_INDEX.get(resolved)
    if entry is None:
        return path

    bucket, key, _ = entry
    file_lock = _get_file_lock(resolved)
    with file_lock:
        if path.exists() and path.is_file() and path.stat().st_size > 0:
            return path
        client = get_s3_client()
        return _download_s3_object_to_path(client, bucket, key, path)


def prefetch_s3_files(paths: list[Path], max_workers: int = 2) -> int:
    """Download any missing S3-backed paths with bounded concurrency into the local dataset cache."""
    missing: list[Path] = []
    for p in paths:
        if is_registered_s3_path(p) and (not p.exists() or not p.is_file() or p.stat().st_size == 0):
            missing.append(p)

    if not missing:
        return 0

    worker_count = max(1, min(max_workers, len(missing)))
    downloaded = 0
    errors: list[str] = []

    def _fetch_one(target: Path) -> None:
        ensure_local_dataset_file(target)

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = {pool.submit(_fetch_one, p): p for p in missing}
        for fut in as_completed(futures):
            try:
                fut.result()
                downloaded += 1
            except Exception as exc:
                errors.append(str(exc))

    if errors:
        raise S3StorageError(errors[0])
    return downloaded


def list_s3_dataset(source_uri: str, force_refresh: bool = False) -> dict[str, Any]:
    """Scan an S3 bucket/prefix matching the 6 waste category folders without downloading images."""
    try:
        bucket, prefix = parse_s3_uri(source_uri, enforce_configured_scope=True)
    except S3StorageError as exc:
        return {
            "loaded": False,
            "data_dir": source_uri,
            "message": str(exc),
            "counts": {DISPLAY_NAMES[c]: 0 for c in CATEGORIES},
            "raw_counts": {c: 0 for c in CATEGORIES},
            "total_images": 0,
            "samples": [],
            "missing_categories": list(CATEGORIES),
            "license_info": "Not verified (S3 configuration error)",
            "storage_backend": "s3",
        }

    cfg = get_s3_settings()
    cache_key = (bucket, prefix)
    if not force_refresh and cfg["cache_ttl"] > 0:
        with _LOCK:
            cached = _S3_LISTING_CACHE.get(cache_key)
            if cached is not None and (time.time() - cached[0]) <= cfg["cache_ttl"]:
                return cached[1]

    list_prefix = f"{prefix}/" if prefix else ""
    cat_keys: dict[str, list[tuple[str, int]]] = {cat: [] for cat in CATEGORIES}
    present_categories: set[str] = set()
    license_key: str | None = None

    try:
        client = get_s3_client()
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=list_prefix):
            for obj in page.get("Contents", []) or []:
                key = str(obj.get("Key", ""))
                if not key or key.endswith("/"):
                    continue
                rel = key[len(list_prefix):] if list_prefix and key.startswith(list_prefix) else key
                parts = [p for p in rel.split("/") if p]
                if len(parts) == 1 and parts[0] == "LICENSE_TRASHNET.txt":
                    license_key = key
                    continue
                if len(parts) == 2 and parts[0] in CLASS_TO_IDX:
                    cat = parts[0]
                    present_categories.add(cat)
                    filename = parts[1]
                    if Path(filename).suffix.lower() in ALLOWED_EXTENSIONS:
                        cat_keys[cat].append((key, int(obj.get("Size", 0) or 0)))
    except Exception as exc:
        err = _translate_boto_error(exc, "list dataset", bucket=bucket)
        return {
            "loaded": False,
            "data_dir": source_uri,
            "message": str(err),
            "counts": {DISPLAY_NAMES[c]: 0 for c in CATEGORIES},
            "raw_counts": {c: 0 for c in CATEGORIES},
            "total_images": 0,
            "samples": [],
            "missing_categories": list(CATEGORIES),
            "license_info": "Not verified (S3 listing error)",
            "storage_backend": "s3",
        }

    missing_categories = [c for c in CATEGORIES if c not in present_categories]
    raw_counts = {c: len(cat_keys[c]) for c in CATEGORIES}
    display_counts = {DISPLAY_NAMES[c]: raw_counts[c] for c in CATEGORIES}
    samples: list[tuple[Path, int]] = []
    new_index: dict[str, tuple[str, str, int]] = {}

    for cat in CATEGORIES:
        label_idx = CLASS_TO_IDX[cat]
        for key, size in sorted(cat_keys[cat], key=lambda item: item[0]):
            local_path = _build_cache_path(bucket, key)
            resolved_key = str(local_path.resolve())
            new_index[resolved_key] = (bucket, key, size)
            samples.append((local_path, label_idx))

    with _LOCK:
        _S3_KEY_INDEX.update(new_index)

    license_info = "Cloud S3 dataset (verify dataset license terms before distribution)"
    if license_key is not None:
        local_license = _build_cache_path(bucket, license_key)
        try:
            if not local_license.exists():
                _download_s3_object_to_path(client, bucket, license_key, local_license)
            first_line = local_license.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
            license_info = f"TrashNet ({first_line})"
        except Exception:
            license_info = "TrashNet (Amazon S3 shared bucket)"

    total_images = len(samples)
    if missing_categories:
        return {
            "loaded": False,
            "data_dir": source_uri,
            "message": (
                "S3 dataset incomplete: missing category folder(s): "
                + ", ".join(missing_categories)
            ),
            "counts": display_counts,
            "raw_counts": raw_counts,
            "total_images": total_images,
            "samples": samples,
            "missing_categories": missing_categories,
            "license_info": license_info,
            "storage_backend": "s3",
        }

    if total_images == 0:
        return {
            "loaded": False,
            "data_dir": source_uri,
            "message": f"S3 dataset not loaded: no JPG/JPEG/PNG images found under '{source_uri}'.",
            "counts": display_counts,
            "raw_counts": raw_counts,
            "total_images": 0,
            "samples": [],
            "missing_categories": [],
            "license_info": license_info,
            "storage_backend": "s3",
        }

    empty_cats = [c for c, count in raw_counts.items() if count == 0]
    if empty_cats:
        return {
            "loaded": False,
            "data_dir": source_uri,
            "message": "S3 dataset incomplete: empty category folder(s): " + ", ".join(empty_cats),
            "counts": display_counts,
            "raw_counts": raw_counts,
            "total_images": total_images,
            "samples": samples,
            "missing_categories": empty_cats,
            "license_info": license_info,
            "storage_backend": "s3",
        }

    result = {
        "loaded": True,
        "data_dir": source_uri,
        "message": f"Dataset loaded successfully from Amazon S3 ({total_images} images across {len(CATEGORIES)} categories).",
        "counts": display_counts,
        "raw_counts": raw_counts,
        "total_images": total_images,
        "samples": samples,
        "missing_categories": [],
        "license_info": license_info,
        "storage_backend": "s3",
    }
    with _LOCK:
        _S3_LISTING_CACHE[cache_key] = (time.time(), result)
    return result


def _artifact_specs() -> list[tuple[Path, str]]:
    """Return persistent model and evaluation artifact paths paired with relative S3 suffixes."""
    return [
        (BEST_MODEL_PATH, "models/best_model.pth"),
        (LAST_CHECKPOINT_PATH, "models/last_checkpoint.pth"),
        (TRAINING_HISTORY_PATH, "models/training_history.json"),
        (EVALUATION_METRICS_PATH, "models/evaluation_metrics.json"),
        (CONFUSION_MATRIX_PATH, "outputs/confusion_matrix.png"),
        (CLASSIFICATION_REPORT_PATH, "outputs/classification_report.txt"),
        (TRAINING_LOSS_PLOT_PATH, "outputs/training_loss.png"),
        (VALIDATION_LOSS_PLOT_PATH, "outputs/validation_loss.png"),
    ]


def _artifact_s3_key(relative_suffix: str, artifacts_prefix: str) -> str:
    return f"{artifacts_prefix}/{relative_suffix}" if artifacts_prefix else relative_suffix


def sync_artifacts_from_s3(force: bool = False) -> dict[str, Any]:
    """Pull missing or newer persisted model checkpoints & metrics from Amazon S3 on startup."""
    global _LAST_ARTIFACT_SYNC_ERROR, _ARTIFACTS_SYNCED_ONCE
    cfg = get_s3_settings()
    if not is_s3_enabled() or not cfg["sync_artifacts"]:
        return {"synced": False, "downloaded": [], "error": None}

    with _LOCK:
        if _ARTIFACTS_SYNCED_ONCE and not force and BEST_MODEL_PATH.exists():
            return {"synced": True, "downloaded": [], "error": _LAST_ARTIFACT_SYNC_ERROR}

    downloaded: list[str] = []
    try:
        client = get_s3_client()
        for local_path, rel_suffix in _artifact_specs():
            s3_key = _artifact_s3_key(rel_suffix, cfg["artifacts_prefix"])
            try:
                head = client.head_object(Bucket=cfg["bucket"], Key=s3_key)
            except ClientError as exc:
                err_code = str(exc.response.get("Error", {}).get("Code", ""))
                status_code = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if err_code in ("404", "NoSuchKey", "NotFound") or status_code == 404:
                    continue
                raise

            remote_mtime = 0.0
            last_modified = head.get("LastModified")
            if last_modified is not None and hasattr(last_modified, "timestamp"):
                remote_mtime = float(last_modified.timestamp())
            remote_size = int(head.get("ContentLength", 0) or 0)

            needs_download = not local_path.exists() or local_path.stat().st_size == 0
            if not needs_download and remote_mtime > (local_path.stat().st_mtime + 1.0):
                needs_download = True
            if not needs_download and remote_size > 0 and local_path.stat().st_size != remote_size and force:
                needs_download = True

            if needs_download:
                _download_s3_object_to_path(client, cfg["bucket"], s3_key, local_path)
                downloaded.append(rel_suffix)

        with _LOCK:
            _LAST_ARTIFACT_SYNC_ERROR = None
            _ARTIFACTS_SYNCED_ONCE = True
        return {"synced": True, "downloaded": downloaded, "error": None}
    except Exception as exc:
        err = _translate_boto_error(exc, "sync model artifacts", bucket=cfg["bucket"])
        with _LOCK:
            _LAST_ARTIFACT_SYNC_ERROR = str(err)
            _ARTIFACTS_SYNCED_ONCE = True
        return {"synced": False, "downloaded": downloaded, "error": str(err)}


def get_last_artifact_sync_error() -> str | None:
    """Return the most recent S3 artifact sync error, if any."""
    with _LOCK:
        return _LAST_ARTIFACT_SYNC_ERROR


def upload_artifact_to_s3(local_path: str | Path) -> bool:
    """Persist an authorized training/evaluation artifact file to the configured S3 artifact prefix."""
    cfg = get_s3_settings()
    if not is_s3_enabled() or not cfg["sync_artifacts"] or not cfg["allow_artifact_upload"]:
        return False

    path = Path(local_path)
    if not path.exists() or not path.is_file():
        return False

    resolved_target = path.resolve()
    rel_suffix: str | None = None
    for spec_path, spec_suffix in _artifact_specs():
        if spec_path.resolve() == resolved_target:
            rel_suffix = spec_suffix
            break
    if rel_suffix is None:
        return False

    s3_key = _artifact_s3_key(rel_suffix, cfg["artifacts_prefix"])
    try:
        client = get_s3_client()
        client.upload_file(str(path), cfg["bucket"], s3_key)
        return True
    except Exception as exc:
        raise _translate_boto_error(exc, f"upload artifact '{rel_suffix}'", bucket=cfg["bucket"]) from exc


def check_bucket_privacy(bucket: str | None = None) -> dict[str, Any]:
    """Verify whether the target S3 bucket blocks public access."""
    cfg = get_s3_settings()
    target_bucket = bucket or cfg["bucket"]
    if not target_bucket:
        raise S3StorageError("S3_BUCKET_NAME is not configured.")
    try:
        client = get_s3_client()
        resp = client.get_public_access_block(Bucket=target_bucket)
        pab = resp.get("PublicAccessBlockConfiguration", {})
        all_blocked = all(
            bool(pab.get(flag, False))
            for flag in (
                "BlockPublicAcls",
                "IgnorePublicAcls",
                "BlockPublicPolicy",
                "RestrictPublicBuckets",
            )
        )
        return {"bucket": target_bucket, "private": all_blocked, "config": pab}
    except Exception as exc:
        raise _translate_boto_error(exc, "verify bucket privacy", bucket=target_bucket) from exc
