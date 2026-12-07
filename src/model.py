"""MobileNetV2 transfer learning architecture and checkpoint persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from src.storage import (
    get_last_artifact_sync_error,
    sync_artifacts_from_s3,
    upload_artifact_to_s3,
)
from utils.config import (
    BEST_MODEL_PATH,
    CATEGORIES,
    CLASS_TO_IDX,
    CPU_THREADS,
    DISPLAY_CLASS_LIST,
    MODEL_ARCHITECTURE,
    UNFREEZE_FROM_BLOCK,
)


_MODEL_CACHE: dict[str, tuple[float, str, nn.Module, dict[str, Any]]] = {}


def invalidate_model_cache() -> None:
    """Clear the in-memory model cache (used after saving a newly trained checkpoint)."""
    _MODEL_CACHE.clear()


def set_feature_grad_mode(model: nn.Module, unfreeze_from_block: int) -> None:
    """Freeze feature blocks before unfreeze_from_block and unfreeze later blocks."""
    for idx, block in enumerate(model.features):
        requires_grad = idx >= unfreeze_from_block
        for param in block.parameters():
            param.requires_grad = requires_grad


def get_device() -> torch.device:
    """Configure and return the compute device (CPU-optimized when CUDA is unavailable)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(CPU_THREADS)
    return torch.device("cpu")


def build_mobilenet_v2(
    num_classes: int = len(CATEGORIES),
    pretrained: bool = True,
    unfreeze_from_block: int = UNFREEZE_FROM_BLOCK,
) -> nn.Module:
    """Build a MobileNetV2 model adapted for six-class waste classification."""
    if pretrained:
        try:
            weights = MobileNet_V2_Weights.IMAGENET1K_V1
            model = mobilenet_v2(weights=weights)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load pretrained MobileNetV2 weights. "
                "Ensure internet access is available on first run or cached weights exist in .cache/torch."
            ) from exc
    else:
        model = mobilenet_v2(weights=None)

    # Freeze feature extraction layers initially (unfreeze_from_block >= 19 freezes all features)
    set_feature_grad_mode(model, unfreeze_from_block)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def get_model_summary(model: nn.Module) -> dict[str, Any]:
    """Return parameter counts and architecture details for the model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "architecture": MODEL_ARCHITECTURE,
        "num_classes": len(CATEGORIES),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(total_params - trainable_params),
    }


def save_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path = BEST_MODEL_PATH,
    epoch: int = 0,
    val_loss: float = 0.0,
    val_accuracy: float = 0.0,
    history: dict[str, list[float]] | None = None,
    optimizer_state_dict: dict[str, Any] | None = None,
    scheduler_state_dict: dict[str, Any] | None = None,
    best_epoch: int | None = None,
    best_val_accuracy: float | None = None,
    best_val_loss: float | None = None,
) -> Path:
    """Save the trained MobileNetV2 weights and optional optimizer/scheduler resume state."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "architecture": MODEL_ARCHITECTURE,
        "num_classes": len(CATEGORIES),
        "categories": list(CATEGORIES),
        "display_classes": list(DISPLAY_CLASS_LIST),
        "class_to_idx": dict(CLASS_TO_IDX),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "val_accuracy": float(val_accuracy),
        "best_epoch": int(best_epoch if best_epoch is not None else epoch),
        "best_val_accuracy": float(best_val_accuracy if best_val_accuracy is not None else val_accuracy),
        "best_val_loss": float(best_val_loss if best_val_loss is not None else val_loss),
        "history": history or {},
        "model_state_dict": model.state_dict(),
    }
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = optimizer_state_dict
    if scheduler_state_dict is not None:
        payload["scheduler_state_dict"] = scheduler_state_dict
    torch.save(payload, path)
    invalidate_model_cache()
    try:
        upload_artifact_to_s3(path)
    except Exception:
        pass
    return path


def load_trained_model(
    checkpoint_path: str | Path = BEST_MODEL_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load and cache a saved MobileNetV2 checkpoint for evaluation or inference."""
    path = Path(checkpoint_path)
    if (not path.exists() or not path.is_file()) and path.resolve() == BEST_MODEL_PATH.resolve():
        sync_artifacts_from_s3()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(
            f"Trained model file not found at '{path}'. Train the model first before running evaluation or prediction."
        )

    target_device = device or get_device()
    cache_key = str(path.resolve())
    mtime = path.stat().st_mtime
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime and cached[1] == str(target_device):
        return cached[2], cached[3]

    try:
        checkpoint = torch.load(path, map_location=target_device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model checkpoint '{path}': {exc}") from exc

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint structure in '{path}'.")

    num_classes = int(checkpoint.get("num_classes", len(CATEGORIES)))
    if num_classes != len(CATEGORIES):
        raise ValueError(
            f"Checkpoint class count mismatch in '{path}': expected {len(CATEGORIES)}, got {num_classes}."
        )

    model = build_mobilenet_v2(num_classes=num_classes, pretrained=False)
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as exc:
        raise RuntimeError(f"Model state dict mismatch in '{path}': {exc}") from exc

    model.to(target_device)
    model.eval()
    _MODEL_CACHE[cache_key] = (mtime, str(target_device), model, checkpoint)
    return model, checkpoint


def preload_saved_model(checkpoint_path: str | Path = BEST_MODEL_PATH) -> dict[str, Any]:
    """Validate and preload an existing checkpoint at startup without triggering training."""
    path = Path(checkpoint_path)
    if path.resolve() == BEST_MODEL_PATH.resolve():
        sync_artifacts_from_s3()
    if not path.exists() or not path.is_file():
        sync_err = get_last_artifact_sync_error() if path.resolve() == BEST_MODEL_PATH.resolve() else None
        status_text = (
            f"Model Not Found ({sync_err})"
            if sync_err
            else "Model Not Found — Train the model first"
        )
        return {
            "loaded": False,
            "status_text": status_text,
            "checkpoint": None,
        }
    try:
        _, checkpoint = load_trained_model(checkpoint_path=path)
        arch = checkpoint.get("architecture", MODEL_ARCHITECTURE)
        classes = checkpoint.get("display_classes", DISPLAY_CLASS_LIST)
        val_acc = checkpoint.get("best_val_accuracy", checkpoint.get("val_accuracy"))
        acc_note = f", best val acc: {float(val_acc) * 100:.2f}%" if val_acc is not None else ""
        return {
            "loaded": True,
            "status_text": f"Model Loaded ({arch}, {len(classes)} classes{acc_note})",
            "checkpoint": checkpoint,
        }
    except Exception as exc:
        return {
            "loaded": False,
            "status_text": f"Model Load Error: {exc}",
            "checkpoint": None,
        }
