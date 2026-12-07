"""Image loading and preprocessing pipeline using OpenCV and PyTorch transforms."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from src.storage import ensure_local_dataset_file, is_registered_s3_path, is_s3_uri
from utils.config import (
    ALLOWED_EXTENSIONS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def validate_image_extension(file_path: str | Path) -> Path:
    """Validate that a file path exists and has a supported JPG/JPEG/PNG extension."""
    path = Path(file_path)
    if is_registered_s3_path(path):
        path = ensure_local_dataset_file(path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(ext.upper().lstrip(".") for ext in ALLOWED_EXTENSIONS)
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. Allowed formats: {allowed}."
        )
    return path


def _normalize_array_to_rgb(image: np.ndarray) -> np.ndarray:
    """Validate an image numpy array and return a 3-channel uint8 RGB image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Corrupted or empty image array.")

    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = image
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    else:
        raise ValueError(
            f"Incorrect image dimensions {image.shape}. Expected 2D grayscale or 3-channel RGB/RGBA image."
        )

    if rgb.shape[0] < 2 or rgb.shape[1] < 2:
        raise ValueError(
            f"Image dimensions too small: {rgb.shape[1]}x{rgb.shape[0]}. Minimum is 2x2 pixels."
        )

    if rgb.dtype != np.uint8:
        if np.issubdtype(rgb.dtype, np.floating) and rgb.max() <= 1.0:
            rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    return rgb


def load_image_cv2(image_input: str | Path | np.ndarray | Image.Image) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Load an image from disk, numpy array, or PIL Image and convert it to RGB via OpenCV."""
    if isinstance(image_input, (str, Path)):
        path = validate_image_extension(image_input)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Corrupted or unreadable image file: {path.name}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        rgb_pil = image_input.convert("RGB")
        rgb = np.array(rgb_pil, dtype=np.uint8)
    elif isinstance(image_input, np.ndarray):
        # Gradio Image(type='numpy') supplies RGB arrays directly
        rgb = _normalize_array_to_rgb(image_input)
    else:
        raise TypeError(
            f"Unsupported image input type: {type(image_input).__name__}."
        )

    rgb = _normalize_array_to_rgb(rgb)
    return rgb, (int(rgb.shape[0]), int(rgb.shape[1]), int(rgb.shape[2]))


def resize_image_cv2(rgb_image: np.ndarray, size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Resize an RGB image using OpenCV."""
    return cv2.resize(rgb_image, size, interpolation=cv2.INTER_AREA)


def get_train_transforms() -> transforms.Compose:
    """Return PyTorch transforms with data augmentation for training."""
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms() -> transforms.Compose:
    """Return deterministic PyTorch transforms for validation, testing, and prediction."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def tensor_to_display_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized (3, H, W) tensor back to a displayable uint8 RGB array."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    unnormalized = torch.clamp(tensor * std + mean, 0.0, 1.0)
    return (unnormalized.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)


_PREPROCESSED_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SHARED_STATE_LOCK = threading.Lock()
_ACTIVE_SHARED_IMAGE: dict[str, str | None] = {
    "dataset_dir": None,
    "selected_image_path": None,
    "preprocessed_image_path": None,
}


def set_shared_image_reference(
    image_path: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    preprocessed_path: str | Path | None = None,
) -> dict[str, str | None]:
    """Persist the active dataset directory and selected/preprocessed image paths in backend state."""
    with _SHARED_STATE_LOCK:
        if dataset_dir is not None:
            ds_str = str(dataset_dir).strip()
            if is_s3_uri(ds_str):
                _ACTIVE_SHARED_IMAGE["dataset_dir"] = ds_str
            else:
                _ACTIVE_SHARED_IMAGE["dataset_dir"] = str(Path(ds_str).resolve()) if Path(ds_str).exists() else ds_str
        if image_path is not None:
            p = Path(image_path)
            _ACTIVE_SHARED_IMAGE["selected_image_path"] = str(p.resolve()) if p.exists() or is_registered_s3_path(p) else str(p)
        if preprocessed_path is not None:
            p = Path(preprocessed_path)
            _ACTIVE_SHARED_IMAGE["preprocessed_image_path"] = str(p.resolve()) if p.exists() or is_registered_s3_path(p) else str(p)
        return dict(_ACTIVE_SHARED_IMAGE)


def get_shared_image_reference() -> dict[str, str | None]:
    """Return the current shared backend image and dataset references."""
    with _SHARED_STATE_LOCK:
        return dict(_ACTIVE_SHARED_IMAGE)


def cache_preprocessed_result(image_path: str | Path, prep_result: dict[str, Any]) -> str:
    """Cache deterministic preprocessing artifacts for reuse by Waste Image Classification."""
    path = Path(image_path).resolve()
    mtime = path.stat().st_mtime if path.exists() else -1.0
    key = str(path)
    with _SHARED_STATE_LOCK:
        _PREPROCESSED_CACHE[key] = (mtime, prep_result)
        _ACTIVE_SHARED_IMAGE["preprocessed_image_path"] = key
        _ACTIVE_SHARED_IMAGE["selected_image_path"] = key
    return key


def get_cached_preprocessed(image_path: str | Path | None) -> dict[str, Any] | None:
    """Return cached preprocessing artifacts if image_path was already preprocessed and unchanged."""
    if not image_path:
        return None
    try:
        path = Path(image_path).resolve()
    except Exception:
        return None
    if not path.exists() or not path.is_file():
        return None
    mtime = path.stat().st_mtime
    with _SHARED_STATE_LOCK:
        entry = _PREPROCESSED_CACHE.get(str(path))
        if entry is not None and entry[0] == mtime:
            return entry[1]
    return None


def preprocess_image_cv2(
    image_input: str | Path | np.ndarray | Image.Image,
    training: bool = False,
) -> dict[str, Any]:
    """Run the full OpenCV + PyTorch preprocessing pipeline and return artifacts and metadata."""
    original_rgb, original_dims = load_image_cv2(image_input)
    resized_rgb = resize_image_cv2(original_rgb, IMAGE_SIZE)
    resized_dims = (int(resized_rgb.shape[0]), int(resized_rgb.shape[1]), int(resized_rgb.shape[2]))

    pil_resized = Image.fromarray(resized_rgb)
    transform = get_train_transforms() if training else get_eval_transforms()
    tensor = transform(pil_resized)
    preprocessed_preview = tensor_to_display_image(tensor)

    return {
        "original_rgb": original_rgb,
        "resized_rgb": resized_rgb,
        "preprocessed_preview": preprocessed_preview,
        "tensor": tensor,
        "original_dims": original_dims,
        "resized_dims": resized_dims,
        "tensor_shape": tuple(tensor.shape),
        "tensor_min": float(tensor.min().item()),
        "tensor_max": float(tensor.max().item()),
        "status": (
            f"Preprocessed successfully: loaded RGB image ({original_dims[1]}x{original_dims[0]}), "
            f"resized to {resized_dims[1]}x{resized_dims[0]}, normalized with ImageNet mean/std, "
            f"converted to tensor {tuple(tensor.shape)}."
        ),
    }
