"""Dataset loading, validation, splitting, and visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.config import (
    ALLOWED_EXTENSIONS,
    CATEGORIES,
    CLASS_TO_IDX,
    DATA_DIR,
    DISPLAY_NAMES,
    IMAGE_SIZE,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import seaborn as sns
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

from src.preprocessing import get_eval_transforms, get_train_transforms, load_image_cv2, resize_image_cv2
from src.storage import (
    ensure_local_dataset_file,
    get_default_dataset_source,
    is_s3_enabled,
    is_s3_uri,
    list_s3_dataset,
    prefetch_s3_files,
)


class TrashDataset(Dataset):
    """PyTorch Dataset backed by OpenCV image loading and torchvision transforms."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        training: bool = False,
    ) -> None:
        self.samples = samples
        self.training = training
        self.transform = get_train_transforms() if training else get_eval_transforms()
        prefetch_s3_files([path for path, _ in samples])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        image_path = ensure_local_dataset_file(image_path)
        rgb, _ = load_image_cv2(image_path)
        resized = resize_image_cv2(rgb, IMAGE_SIZE)
        tensor = self.transform(Image.fromarray(resized))
        return tensor, label


_SCAN_CACHE: dict[str, tuple[tuple[tuple[str, float], ...], dict[str, Any]]] = {}


def _get_dir_signature(root: Path) -> tuple[tuple[str, float], ...]:
    """Return lightweight mtime signature for dataset folders to avoid redundant disk scans."""
    sig: list[tuple[str, float]] = []
    if not root.exists():
        return tuple(sig)
    sig.append((str(root), root.stat().st_mtime))
    for cat in CATEGORIES:
        cat_dir = root / cat
        if cat_dir.exists() and cat_dir.is_dir():
            sig.append((cat, cat_dir.stat().st_mtime))
        else:
            sig.append((cat, -1.0))
    return tuple(sig)


def scan_dataset(
    data_dir: str | Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Inspect a waste dataset (Amazon S3 or local directory) and return real counts and sample paths."""
    raw_source = get_default_dataset_source() if data_dir is None else str(data_dir)
    if is_s3_uri(raw_source):
        return list_s3_dataset(raw_source, force_refresh=force_refresh)
    if Path(raw_source) == DATA_DIR and is_s3_enabled():
        return list_s3_dataset(get_default_dataset_source(), force_refresh=force_refresh)

    root = Path(raw_source)
    cache_key = str(root.resolve()) if root.exists() else str(root)
    sig = _get_dir_signature(root)
    cached = _SCAN_CACHE.get(cache_key)
    if not force_refresh and cached is not None and cached[0] == sig:
        return cached[1]
    if not root.exists() or not root.is_dir():
        return {
            "loaded": False,
            "data_dir": str(root),
            "message": f"Dataset not loaded: directory '{root}' does not exist.",
            "counts": {DISPLAY_NAMES[c]: 0 for c in CATEGORIES},
            "raw_counts": {c: 0 for c in CATEGORIES},
            "total_images": 0,
            "samples": [],
            "missing_categories": list(CATEGORIES),
            "license_info": "Not verified (dataset directory missing)",
        }

    missing_categories: list[str] = []
    raw_counts: dict[str, int] = {}
    samples: list[tuple[Path, int]] = []

    for cat in CATEGORIES:
        cat_dir = root / cat
        if not cat_dir.exists() or not cat_dir.is_dir():
            missing_categories.append(cat)
            raw_counts[cat] = 0
            continue

        files = sorted(
            p
            for p in cat_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        )
        raw_counts[cat] = len(files)
        label_idx = CLASS_TO_IDX[cat]
        for file_path in files:
            samples.append((file_path, label_idx))

    total_images = len(samples)
    display_counts = {DISPLAY_NAMES[cat]: raw_counts[cat] for cat in CATEGORIES}

    license_file = root / "LICENSE_TRASHNET.txt"
    if license_file.exists():
        first_line = license_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
        license_info = f"TrashNet ({first_line})"
    else:
        license_info = "Local dataset directory (verify dataset license terms before distribution)"

    if missing_categories:
        return {
            "loaded": False,
            "data_dir": str(root),
            "message": (
                "Dataset incomplete: missing category folder(s): "
                + ", ".join(missing_categories)
            ),
            "counts": display_counts,
            "raw_counts": raw_counts,
            "total_images": total_images,
            "samples": samples,
            "missing_categories": missing_categories,
            "license_info": license_info,
        }

    if total_images == 0:
        return {
            "loaded": False,
            "data_dir": str(root),
            "message": f"Dataset not loaded: no JPG/JPEG/PNG images found in '{root}'.",
            "counts": display_counts,
            "raw_counts": raw_counts,
            "total_images": 0,
            "samples": [],
            "missing_categories": [],
            "license_info": license_info,
        }

    empty_cats = [c for c, count in raw_counts.items() if count == 0]
    if empty_cats:
        return {
            "loaded": False,
            "data_dir": str(root),
            "message": "Dataset incomplete: empty category folder(s): " + ", ".join(empty_cats),
            "counts": display_counts,
            "raw_counts": raw_counts,
            "total_images": total_images,
            "samples": samples,
            "missing_categories": empty_cats,
            "license_info": license_info,
        }

    result = {
        "loaded": True,
        "data_dir": str(root),
        "message": f"Dataset loaded successfully ({total_images} images across {len(CATEGORIES)} categories).",
        "counts": display_counts,
        "raw_counts": raw_counts,
        "total_images": total_images,
        "samples": samples,
        "missing_categories": [],
        "license_info": license_info,
    }
    _SCAN_CACHE[cache_key] = (sig, result)
    return result


def create_data_splits(
    data_dir: str | Path = DATA_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Create reproducible stratified train/validation/test splits from the dataset."""
    info = scan_dataset(data_dir)
    if not info["loaded"]:
        raise FileNotFoundError(info["message"])

    samples: list[tuple[Path, int]] = info["samples"]
    labels = [label for _, label in samples]

    if abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) > 1e-6:
        raise ValueError("Train, validation, and test split ratios must sum to 1.0.")

    train_samples, temp_samples, _, temp_labels = train_test_split(
        samples,
        labels,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=seed,
        stratify=labels,
    )

    val_fraction_of_temp = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=(1.0 - val_fraction_of_temp),
        random_state=seed,
        stratify=temp_labels,
    )

    return {
        "info": info,
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
        "split_counts": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
            "total": len(samples),
        },
    }


def get_sample_images(
    data_dir: str | Path | None = None,
    per_class: int = 1,
) -> list[tuple[np.ndarray, str]]:
    """Return actual RGB sample images with category captions for the dashboard gallery."""
    info = scan_dataset(data_dir)
    if not info["loaded"]:
        return []

    by_label: dict[int, list[Path]] = {idx: [] for idx in range(len(CATEGORIES))}
    for file_path, label_idx in info["samples"]:
        by_label.setdefault(int(label_idx), []).append(file_path)

    gallery: list[tuple[np.ndarray, str]] = []
    for cat in CATEGORIES:
        label_idx = CLASS_TO_IDX[cat]
        added = 0
        for file_path in by_label.get(label_idx, []):
            try:
                local_path = ensure_local_dataset_file(file_path)
                rgb, _ = load_image_cv2(local_path)
                gallery.append((rgb, f"{DISPLAY_NAMES[cat]} ({local_path.name})"))
                added += 1
                if added >= per_class:
                    break
            except Exception:
                continue
    return gallery


def get_first_sample_path(data_dir: str | Path | None = None) -> Path | None:
    """Return the path of the first valid image in the dataset, or None if unavailable."""
    info = scan_dataset(data_dir)
    if not info["loaded"] or not info["samples"]:
        return None
    return ensure_local_dataset_file(info["samples"][0][0])


def plot_class_distribution(counts: dict[str, int]) -> plt.Figure:
    """Generate a white-and-green Matplotlib/Seaborn bar chart of category counts."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FBF9")

    labels = list(counts.keys())
    values = list(counts.values())
    palette = ["#2E7D32", "#388E3C", "#43A047", "#4CAF50", "#66BB6A", "#1B5E20"]

    bars = ax.bar(labels, values, color=palette[: len(labels)], edgecolor="#1B5E20", linewidth=0.8)
    ax.set_title("TrashNet Dataset Distribution by Waste Category", fontsize=12, fontweight="bold", color="#1B5E20", pad=12)
    ax.set_xlabel("Waste Category", fontsize=10, color="#234229")
    ax.set_ylabel("Number of Images", fontsize=10, color="#234229")
    ax.tick_params(colors="#234229")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#A5D6A7")
    ax.set_axisbelow(True)

    max_val = max(values) if values else 1
    ax.set_ylim(0, max_val * 1.18 + 1)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(1, max_val * 0.02),
            str(val),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1B5E20",
        )

    plt.tight_layout()
    return fig
