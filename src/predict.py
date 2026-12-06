"""Prediction pipeline connecting uploaded images to the trained MobileNetV2 model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from src.model import get_device, load_trained_model
from src.preprocessing import (
    cache_preprocessed_result,
    get_cached_preprocessed,
    get_shared_image_reference,
    preprocess_image_cv2,
)
from utils.config import BEST_MODEL_PATH, DISPLAY_CLASS_LIST


def predict_waste_category(
    image_input: str | Path | np.ndarray | Image.Image | None = None,
    checkpoint_path: str | Path = BEST_MODEL_PATH,
) -> dict[str, Any]:
    """Classify a single image using the saved MobileNetV2 checkpoint, reusing cached preprocessing if available."""
    if image_input is None:
        shared_path = get_shared_image_reference().get("selected_image_path")
        if shared_path:
            image_input = shared_path
        else:
            raise ValueError("Please select a dataset image or upload a JPG, JPEG, or PNG waste image first.")

    device = get_device()
    model, checkpoint = load_trained_model(checkpoint_path=checkpoint_path, device=device)

    used_cached_preprocessing = False
    prep: dict[str, Any] | None = None
    filename = Path(image_input).name if isinstance(image_input, (str, Path)) else "uploaded_image"

    if isinstance(image_input, (str, Path)):
        prep = get_cached_preprocessed(image_input)
        if prep is not None:
            used_cached_preprocessing = True

    if prep is None:
        prep = preprocess_image_cv2(image_input, training=False)
        if isinstance(image_input, (str, Path)):
            cache_preprocessed_result(image_input, prep)

    tensor = prep["tensor"].unsqueeze(0).to(device)

    class_names = checkpoint.get("display_classes", DISPLAY_CLASS_LIST)
    if len(class_names) != 6:
        class_names = DISPLAY_CLASS_LIST

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    probabilities = {
        str(name): float(prob) for name, prob in zip(class_names, probs)
    }
    best_idx = int(np.argmax(probs))
    predicted_category = str(class_names[best_idx])
    confidence = float(probs[best_idx])

    return {
        "filename": filename,
        "predicted_category": predicted_category,
        "confidence": confidence,
        "probabilities": probabilities,
        "original_dims": prep["original_dims"],
        "resized_dims": prep["resized_dims"],
        "architecture": checkpoint.get("architecture", "MobileNetV2"),
        "used_cached_preprocessing": used_cached_preprocessing,
    }
