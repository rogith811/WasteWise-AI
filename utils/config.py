"""Central configuration and path definitions for Visual Waste Category Recognition."""

from __future__ import annotations

import os
from pathlib import Path

# Project directories (optionally backed by APP_STORAGE_DIR for Render Persistent Disk)
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = Path(os.environ.get("LOCAL_DATA_DIR") or (BASE_DIR / "data"))
_STORAGE_ROOT_RAW: str = os.environ.get("APP_STORAGE_DIR", "").strip()
STORAGE_ROOT: Path = Path(_STORAGE_ROOT_RAW) if _STORAGE_ROOT_RAW else BASE_DIR
MODELS_DIR: Path = STORAGE_ROOT / "models"
OUTPUTS_DIR: Path = STORAGE_ROOT / "outputs"
CACHE_DIR: Path = STORAGE_ROOT / ".cache"
MPL_CACHE_DIR: Path = CACHE_DIR / "matplotlib"
TORCH_CACHE_DIR: Path = CACHE_DIR / "torch"
S3_CACHE_DIR: Path = CACHE_DIR / "s3_dataset"
GRADIO_TEMP_DIR: Path = CACHE_DIR / "gradio_tmp"
UPLOADS_CACHE_DIR: Path = CACHE_DIR / "uploads"

for _directory in (
    MODELS_DIR,
    OUTPUTS_DIR,
    MPL_CACHE_DIR,
    TORCH_CACHE_DIR,
    S3_CACHE_DIR,
    GRADIO_TEMP_DIR,
    UPLOADS_CACHE_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# Amazon S3 cloud storage configuration (read exclusively from environment variables)
AWS_ACCESS_KEY_ID: str = os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
AWS_SECRET_ACCESS_KEY: str = os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip()
AWS_REGION: str = os.environ.get("AWS_REGION", "us-east-1").strip() or "us-east-1"
S3_BUCKET_NAME: str = os.environ.get("S3_BUCKET_NAME", "").strip()
S3_DATASET_PREFIX: str = os.environ.get("S3_DATASET_PREFIX", "dataset").strip().strip("/")
S3_ARTIFACTS_PREFIX: str = os.environ.get("S3_ARTIFACTS_PREFIX", "artifacts").strip().strip("/")
S3_STORAGE_MODE: str = os.environ.get("STORAGE_BACKEND", "auto").strip().lower()
S3_SYNC_ARTIFACTS: bool = os.environ.get("S3_SYNC_ARTIFACTS", "true").strip().lower() in ("1", "true", "yes", "on")
S3_ALLOW_ARTIFACT_UPLOAD: bool = os.environ.get("S3_ALLOW_ARTIFACT_UPLOAD", "true").strip().lower() in ("1", "true", "yes", "on")
S3_CACHE_TTL_SECONDS: int = int(os.environ.get("S3_CACHE_TTL_SECONDS", "300"))
S3_CONNECT_TIMEOUT: int = int(os.environ.get("S3_CONNECT_TIMEOUT", "10"))
S3_READ_TIMEOUT: int = int(os.environ.get("S3_READ_TIMEOUT", "30"))

# Keep Matplotlib, PyTorch, and Gradio caches inside writable project/storage directories
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
os.environ.setdefault("GRADIO_TEMP_DIR", str(GRADIO_TEMP_DIR))

if os.environ.get("RENDER") or os.environ.get("PORT"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Ensure SSL certificate bundle is available on Windows for downloading pretrained weights
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

# Artifact paths
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.pth"
LAST_CHECKPOINT_PATH: Path = MODELS_DIR / "last_checkpoint.pth"
TRAINING_HISTORY_PATH: Path = MODELS_DIR / "training_history.json"
EVALUATION_METRICS_PATH: Path = MODELS_DIR / "evaluation_metrics.json"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"
TRAINING_LOSS_PLOT_PATH: Path = OUTPUTS_DIR / "training_loss.png"
VALIDATION_LOSS_PLOT_PATH: Path = OUTPUTS_DIR / "validation_loss.png"
CLASSIFICATION_REPORT_PATH: Path = OUTPUTS_DIR / "classification_report.txt"

# Waste categories (canonical folder names and user-facing display labels)
CATEGORIES: list[str] = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
DISPLAY_NAMES: dict[str, str] = {
    "cardboard": "Cardboard",
    "glass": "Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "trash": "Trash",
}
CLASS_TO_IDX: dict[str, int] = {cat: idx for idx, cat in enumerate(CATEGORIES)}
IDX_TO_CLASS: dict[int, str] = {idx: DISPLAY_NAMES[cat] for idx, cat in enumerate(CATEGORIES)}
DISPLAY_CLASS_LIST: list[str] = [DISPLAY_NAMES[cat] for cat in CATEGORIES]

# Image & preprocessing settings
ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]

# Dataset split & reproducibility settings
RANDOM_SEED: int = 42
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Model & CPU-optimized training defaults
MODEL_ARCHITECTURE: str = "MobileNetV2"
DEFAULT_EPOCHS: int = 10
DEFAULT_BATCH_SIZE: int = 4  # Low-memory batch size for Render CPU deployment
DEFAULT_LEARNING_RATE: float = 1e-3
UNFREEZE_FROM_BLOCK: int = 19  # Freeze all MobileNetV2 feature blocks initially
SELECTIVE_FINETUNE_BLOCK: int = 17  # Last 2 blocks if selective fine-tuning is needed
SELECTIVE_FINETUNE_THRESHOLD: float = 0.85
EARLY_STOPPING_PATIENCE: int = 3
NUM_WORKERS: int = 0  # Safe default on Windows/Render for PyTorch DataLoader and Gradio
CPU_THREADS: int = int(os.environ.get("CPU_THREADS") or (1 if os.environ.get("RENDER") else max(1, min(4, (os.cpu_count() or 4)))))
