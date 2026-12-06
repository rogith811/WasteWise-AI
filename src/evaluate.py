"""Model evaluation on the held-out test split, confusion matrix, and classification report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import utils.config  # noqa: F401 - configure MPLCONFIGDIR before matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch.utils.data import DataLoader

from src.dataset import TrashDataset, create_data_splits
from src.model import get_device, load_trained_model
from src.storage import sync_artifacts_from_s3, upload_artifact_to_s3
from utils.config import (
    BEST_MODEL_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DISPLAY_CLASS_LIST,
    EVALUATION_METRICS_PATH,
    NUM_WORKERS,
    RANDOM_SEED,
)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path = CONFUSION_MATRIX_PATH) -> plt.Figure:
    """Plot and save a Seaborn confusion matrix heatmap with green theme styling."""
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.6,
        linecolor="#E8F5E9",
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Held-Out Test Set)", fontsize=13, fontweight="bold", color="#1B5E20", pad=12)
    ax.set_xlabel("Predicted Category", fontsize=10.5, fontweight="bold", color="#234229", labelpad=8)
    ax.set_ylabel("True Category", fontsize=10.5, fontweight="bold", color="#234229", labelpad=8)
    plt.xticks(rotation=25, ha="right", color="#234229")
    plt.yticks(rotation=0, color="#234229")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def evaluate_model(
    data_dir: str | Path = DATA_DIR,
    checkpoint_path: str | Path = BEST_MODEL_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Evaluate the saved model strictly on the held-out test set."""
    device = get_device()
    model, checkpoint = load_trained_model(checkpoint_path=checkpoint_path, device=device)

    splits = create_data_splits(data_dir=data_dir, seed=RANDOM_SEED)
    test_samples = splits["test"]
    test_dataset = TrashDataset(test_samples, training=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    y_true: list[int] = []
    y_pred: list[int] = []

    model.eval()
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(targets.tolist())

    if not y_true:
        raise RuntimeError("Test dataset produced zero evaluation samples.")

    labels = list(range(len(DISPLAY_CLASS_LIST)))
    accuracy = float(accuracy_score(y_true, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=DISPLAY_CLASS_LIST,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_fig = plot_confusion_matrix(cm, DISPLAY_CLASS_LIST, output_path=CONFUSION_MATRIX_PATH)
    plt.close(cm_fig)

    CLASSIFICATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLASSIFICATION_REPORT_PATH.write_text(report_text, encoding="utf-8")

    metrics = {
        "evaluated": True,
        "architecture": checkpoint.get("architecture", "MobileNetV2"),
        "test_samples": len(y_true),
        "accuracy": round(accuracy, 4),
        "precision_macro": round(float(precision_macro), 4),
        "recall_macro": round(float(recall_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(precision_weighted), 4),
        "recall_weighted": round(float(recall_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_text,
    }
    EVALUATION_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for _art in (CONFUSION_MATRIX_PATH, CLASSIFICATION_REPORT_PATH, EVALUATION_METRICS_PATH):
        try:
            upload_artifact_to_s3(_art)
        except Exception:
            pass
    return metrics


def get_evaluation_status() -> dict[str, Any]:
    """Return real saved evaluation status and metrics from disk (synced with S3 if configured)."""
    if not EVALUATION_METRICS_PATH.exists() or not EVALUATION_METRICS_PATH.is_file():
        sync_artifacts_from_s3()
    if not EVALUATION_METRICS_PATH.exists() or not EVALUATION_METRICS_PATH.is_file():
        return {
            "evaluated": False,
            "status_text": "Model not evaluated",
            "metrics": None,
        }
    try:
        metrics = json.loads(EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))
        acc_pct = metrics.get("accuracy", 0.0) * 100.0
        return {
            "evaluated": True,
            "status_text": f"Evaluated on {metrics.get('test_samples', 0)} test images (Accuracy: {acc_pct:.2f}%)",
            "metrics": metrics,
        }
    except Exception:
        return {
            "evaluated": False,
            "status_text": "Evaluation metrics file unreadable",
            "metrics": None,
        }


def main() -> None:
    """CLI entry point for test-set evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained MobileNetV2 on held-out test set.")
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--checkpoint", type=str, default=str(BEST_MODEL_PATH))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    metrics = evaluate_model(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
    )
    print(f"Test Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro Precision: {metrics['precision_macro'] * 100:.2f}%")
    print(f"Macro Recall: {metrics['recall_macro'] * 100:.2f}%")
    print(f"Macro F1-Score: {metrics['f1_macro'] * 100:.2f}%")
    print("\nClassification Report:\n")
    print(metrics["classification_report"])


if __name__ == "__main__":
    main()
