"""Training loop, validation loop, checkpointing, and loss/accuracy plotting."""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path
from typing import Any, Callable

import utils.config  # noqa: F401 - configure MPLCONFIGDIR and TORCH_HOME before matplotlib/torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import TrashDataset, create_data_splits
from src.model import (
    build_mobilenet_v2,
    get_device,
    get_model_summary,
    invalidate_model_cache,
    preload_saved_model,
    save_checkpoint,
    set_feature_grad_mode,
)
from src.storage import (
    ensure_local_dataset_file,
    get_default_dataset_source,
    is_s3_uri,
    sync_artifacts_from_s3,
    upload_artifact_to_s3,
)
from utils.config import (
    BEST_MODEL_PATH,
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    EARLY_STOPPING_PATIENCE,
    LAST_CHECKPOINT_PATH,
    MODEL_ARCHITECTURE,
    NUM_WORKERS,
    RANDOM_SEED,
    SELECTIVE_FINETUNE_BLOCK,
    SELECTIVE_FINETUNE_THRESHOLD,
    TRAINING_HISTORY_PATH,
    TRAINING_LOSS_PLOT_PATH,
    UNFREEZE_FROM_BLOCK,
    VALIDATION_LOSS_PLOT_PATH,
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set deterministic random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _plot_curve(
    epochs: list[int],
    values_primary: list[float],
    values_secondary: list[float] | None,
    label_primary: str,
    label_secondary: str | None,
    title: str,
    ylabel: str,
    output_path: Path,
) -> plt.Figure:
    """Create and save a clean white-and-green training/validation line plot."""
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FBF9")

    ax.plot(
        epochs,
        values_primary,
        marker="o",
        linewidth=2.2,
        color="#2E7D32",
        label=label_primary,
    )
    if values_secondary is not None and label_secondary is not None:
        ax.plot(
            epochs,
            values_secondary,
            marker="s",
            linewidth=2.2,
            linestyle="--",
            color="#66BB6A",
            label=label_secondary,
        )

    ax.set_title(title, fontsize=12, fontweight="bold", color="#1B5E20", pad=10)
    ax.set_xlabel("Epoch", fontsize=10, color="#234229")
    ax.set_ylabel(ylabel, fontsize=10, color="#234229")
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.45, color="#A5D6A7")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#C8E6C9")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def generate_training_plots(history: dict[str, list[float]]) -> tuple[plt.Figure, plt.Figure]:
    """Generate and save training_loss.png and validation_loss.png from real epoch history."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    train_fig = _plot_curve(
        epochs=epochs,
        values_primary=history["train_loss"],
        values_secondary=[acc * 100.0 for acc in history["train_acc"]],
        label_primary="Training Loss",
        label_secondary="Training Accuracy (%)",
        title="Training Loss & Accuracy per Epoch",
        ylabel="Loss / Accuracy (%)",
        output_path=TRAINING_LOSS_PLOT_PATH,
    )

    val_fig = _plot_curve(
        epochs=epochs,
        values_primary=history["val_loss"],
        values_secondary=[acc * 100.0 for acc in history["val_acc"]],
        label_primary="Validation Loss",
        label_secondary="Validation Accuracy (%)",
        title="Validation Loss & Accuracy per Epoch",
        ylabel="Loss / Accuracy (%)",
        output_path=VALIDATION_LOSS_PLOT_PATH,
    )
    return train_fig, val_fig


def _iter_epoch_batches(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    batch_update_interval: int = 8,
):
    """Execute one training or validation epoch and yield periodic batch progress."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    total_batches = len(loader)
    if total_batches == 0:
        raise RuntimeError("DataLoader produced zero batches during epoch execution.")

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, (inputs, targets) in enumerate(loader, start=1):
            inputs = inputs.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            loss_val = float(loss.item())
            preds = outputs.argmax(dim=1)
            batch_correct = int((preds == targets).sum().item())
            del inputs, targets, outputs, loss, preds

            running_loss += loss_val * batch_size
            correct += batch_correct
            total += int(batch_size)

            is_final = batch_idx == total_batches
            if is_final or batch_idx == 1 or (batch_update_interval > 0 and batch_idx % batch_update_interval == 0):
                yield {
                    "done": is_final,
                    "batch": batch_idx,
                    "total_batches": total_batches,
                    "loss": running_loss / total,
                    "acc": correct / total,
                }


def _resolve_resume_checkpoint(checkpoint_path: Path) -> Path | None:
    """Return the latest usable checkpoint path for resuming training."""
    if LAST_CHECKPOINT_PATH.exists() and LAST_CHECKPOINT_PATH.is_file():
        return LAST_CHECKPOINT_PATH
    if checkpoint_path.exists() and checkpoint_path.is_file():
        return checkpoint_path
    return None


def _iter_frozen_head_batches(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    batch_update_interval: int = 8,
):
    """Run one mini-batch epoch over frozen MobileNetV2 features without retaining dataset embeddings."""
    is_train = optimizer is not None
    model.features.eval()
    model.classifier.train() if is_train else model.classifier.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    total_batches = len(loader)
    if total_batches == 0:
        raise RuntimeError("DataLoader produced zero batches during epoch execution.")

    for batch_idx, (inputs, targets) in enumerate(loader, start=1):
        inputs = inputs.to(device)
        targets = targets.to(device)

        with torch.no_grad():
            feats = model.features(inputs)
            pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
        del inputs, feats

        if is_train:
            optimizer.zero_grad()

        context = torch.enable_grad() if is_train else torch.no_grad()
        with context:
            outputs = model.classifier(pooled)
            loss = criterion(outputs, targets)

            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = targets.size(0)
        loss_val = float(loss.item())
        preds = outputs.argmax(dim=1)
        batch_correct = int((preds == targets).sum().item())
        del pooled, outputs, loss, preds, targets

        running_loss += loss_val * batch_size
        correct += batch_correct
        total += int(batch_size)

        is_final = batch_idx == total_batches
        if is_final or batch_idx == 1 or (batch_update_interval > 0 and batch_idx % batch_update_interval == 0):
            yield {
                "done": is_final,
                "batch": batch_idx,
                "total_batches": total_batches,
                "loss": running_loss / total,
                "acc": correct / total,
            }


def iter_train_epochs(
    data_dir: str | Path = DATA_DIR,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    checkpoint_path: str | Path = BEST_MODEL_PATH,
    resume: bool = False,
    batch_update_interval: int = 2,
    patience: int = EARLY_STOPPING_PATIENCE,
):
    """CPU-optimized training: frozen feature extraction first, selective fine-tuning only if needed, with early stopping."""
    if epochs < 1:
        raise ValueError("Number of epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    set_seed(RANDOM_SEED)
    device = get_device()
    best_ckpt_path = Path(checkpoint_path)

    splits = create_data_splits(data_dir=data_dir, seed=RANDOM_SEED)
    train_dataset_aug = TrashDataset(splits["train"], training=True)
    val_dataset = TrashDataset(splits["val"], training=False)

    train_loader_aug = DataLoader(
        train_dataset_aug,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    # Release any preloaded inference checkpoint before allocating training weights
    invalidate_model_cache()
    gc.collect()

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    start_epoch = 1

    yield {
        "event": "batch_progress",
        "architecture": MODEL_ARCHITECTURE,
        "device": str(device),
        "epochs": 0,
        "target_epochs": int(epochs),
        "current_epoch": 1,
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "best_epoch": 0,
        "best_val_accuracy": 0.0,
        "best_val_loss": 0.0,
        "data_dir": str(data_dir).strip() if is_s3_uri(data_dir) else str(Path(data_dir).resolve()),
        "category_counts": dict(splits["info"]["raw_counts"]),
        "split_counts": splits["split_counts"],
        "history": {k: [] for k in history},
        "phase": "init",
        "batch": 0,
        "total_batches": max(1, len(train_loader_aug)),
        "batch_loss": 0.0,
        "batch_acc": 0.0,
    }

    model = build_mobilenet_v2(pretrained=True, unfreeze_from_block=UNFREEZE_FROM_BLOCK).to(device)
    summary = get_model_summary(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    if resume:
        resume_path = _resolve_resume_checkpoint(best_ckpt_path)
        if resume_path is not None:
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            if "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            loaded_hist = ckpt.get("history") or {}
            if all(k in loaded_hist for k in ("train_loss", "val_loss", "train_acc", "val_acc")):
                history = {k: list(loaded_hist[k]) for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
            completed = len(history["train_loss"])
            if completed > 0:
                best_val_acc = float(ckpt.get("best_val_accuracy", max(history["val_acc"])))
                best_val_loss = float(ckpt.get("best_val_loss", min(history["val_loss"])))
                best_epoch = int(ckpt.get("best_epoch", ckpt.get("epoch", completed)))
                start_epoch = completed + 1
                print(
                    f"Resuming training from '{resume_path.name}' "
                    f"(completed {completed}/{epochs} epochs, best val acc: {best_val_acc * 100:.2f}%).",
                    flush=True,
                )

    def _build_metadata(event: str, current_epoch: int, **extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "event": event,
            "architecture": MODEL_ARCHITECTURE,
            "device": str(device),
            "epochs": len(history["train_loss"]),
            "target_epochs": int(epochs),
            "current_epoch": int(current_epoch),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "best_epoch": int(best_epoch),
            "best_val_accuracy": round(float(max(best_val_acc, 0.0)), 4),
            "best_val_loss": round(float(best_val_loss if best_val_loss < float("inf") else 0.0), 4),
            "data_dir": str(data_dir).strip() if is_s3_uri(data_dir) else str(Path(data_dir).resolve()),
            "category_counts": dict(splits["info"]["raw_counts"]),
            "split_counts": splits["split_counts"],
            "model_summary": summary,
            "history": {k: list(v) for k, v in history.items()},
        }
        payload.update(extra)
        return payload

    def _record_epoch(
        epoch_num: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        optimizer: torch.optim.Optimizer,
        stage_label: str,
    ) -> tuple[bool, dict[str, Any]]:
        nonlocal best_val_acc, best_val_loss, best_epoch
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        improved = val_acc > best_val_acc + 1e-4 or (
            abs(val_acc - best_val_acc) <= 1e-4 and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch_num
            save_checkpoint(
                model=model,
                checkpoint_path=best_ckpt_path,
                epoch=best_epoch,
                val_loss=best_val_loss,
                val_accuracy=best_val_acc,
                history=history,
                optimizer_state_dict=optimizer.state_dict(),
                best_epoch=best_epoch,
                best_val_accuracy=best_val_acc,
                best_val_loss=best_val_loss,
            )

        save_checkpoint(
            model=model,
            checkpoint_path=LAST_CHECKPOINT_PATH,
            epoch=epoch_num,
            val_loss=val_loss,
            val_accuracy=val_acc,
            history=history,
            optimizer_state_dict=optimizer.state_dict(),
            best_epoch=best_epoch,
            best_val_accuracy=best_val_acc,
            best_val_loss=best_val_loss,
        )

        train_fig, val_fig = generate_training_plots(history)
        plt.close(train_fig)
        plt.close(val_fig)
        plt.close("all")

        print(
            f"Epoch [{epoch_num}/{epochs}] ({stage_label}) "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}%",
            flush=True,
        )

        metadata = _build_metadata("epoch_complete", epoch_num, stage=stage_label)
        TRAINING_HISTORY_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for _art in (TRAINING_HISTORY_PATH, TRAINING_LOSS_PLOT_PATH, VALIDATION_LOSS_PLOT_PATH):
            try:
                upload_artifact_to_s3(_art)
            except Exception:
                pass
        return improved, metadata

    if start_epoch > epochs:
        train_fig, val_fig = generate_training_plots(history)
        plt.close(train_fig)
        plt.close(val_fig)
        plt.close("all")
        metadata = _build_metadata("epoch_complete", len(history["train_loss"]), stage="Completed")
        TRAINING_HISTORY_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for _art in (TRAINING_HISTORY_PATH, TRAINING_LOSS_PLOT_PATH, VALIDATION_LOSS_PLOT_PATH):
            try:
                upload_artifact_to_s3(_art)
            except Exception:
                pass
        yield metadata
        return

    current_epoch = start_epoch

    # Stage 1: Freeze MobileNetV2 feature extraction layers and train classifier head mini-batch by mini-batch
    if not resume or start_epoch == 1:
        set_feature_grad_mode(model, UNFREEZE_FROM_BLOCK)
        summary = get_model_summary(model)

        head_optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=learning_rate, weight_decay=1e-4)
        head_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            head_optimizer, mode="max", factor=0.5, patience=1
        )

        epochs_no_improve = 0
        while current_epoch <= epochs:
            train_loss, train_acc = 0.0, 0.0
            for batch_info in _iter_frozen_head_batches(
                model,
                train_loader_aug,
                criterion,
                device,
                optimizer=head_optimizer,
                batch_update_interval=batch_update_interval,
            ):
                train_loss = batch_info["loss"]
                train_acc = batch_info["acc"]
                yield _build_metadata(
                    "batch_progress",
                    current_epoch,
                    phase="head_train",
                    batch=batch_info["batch"],
                    total_batches=batch_info["total_batches"],
                    batch_loss=round(train_loss, 4),
                    batch_acc=round(train_acc, 4),
                )

            val_loss, val_acc = 0.0, 0.0
            for batch_info in _iter_frozen_head_batches(
                model,
                val_loader,
                criterion,
                device,
                optimizer=None,
                batch_update_interval=max(4, batch_update_interval // 2),
            ):
                val_loss = batch_info["loss"]
                val_acc = batch_info["acc"]
                yield _build_metadata(
                    "batch_progress",
                    current_epoch,
                    phase="val",
                    batch=batch_info["batch"],
                    total_batches=batch_info["total_batches"],
                    batch_loss=round(val_loss, 4),
                    batch_acc=round(val_acc, 4),
                )

            head_scheduler.step(val_acc)

            improved, metadata = _record_epoch(
                current_epoch, train_loss, train_acc, val_loss, val_acc, head_optimizer, "Frozen Backbone"
            )
            yield metadata
            gc.collect()
            current_epoch += 1

            if improved:
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(
                        f"Early stopping triggered in Stage 1 after {patience} epochs without validation improvement.",
                        flush=True,
                    )
                    break

    # Stage 2: Selective fine-tuning ONLY if validation accuracy is below threshold (or resuming mid-run)
    needs_finetune = (best_val_acc < SELECTIVE_FINETUNE_THRESHOLD) or resume
    if needs_finetune and current_epoch <= epochs:
        if best_ckpt_path.exists():
            best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            if "model_state_dict" in best_ckpt:
                model.load_state_dict(best_ckpt["model_state_dict"])
            del best_ckpt
            gc.collect()

        set_feature_grad_mode(model, SELECTIVE_FINETUNE_BLOCK)
        summary = get_model_summary(model)
        finetune_lr = min(learning_rate * 0.2, 2e-4)
        ft_optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=finetune_lr,
            weight_decay=1e-4,
        )
        ft_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            ft_optimizer, mode="max", factor=0.5, patience=1
        )
        print(
            f"Starting selective fine-tuning from block {SELECTIVE_FINETUNE_BLOCK} (lr={finetune_lr:.5f}).",
            flush=True,
        )

        epochs_no_improve = 0
        for epoch in range(current_epoch, epochs + 1):
            train_loss, train_acc = 0.0, 0.0
            for batch_info in _iter_epoch_batches(
                model, train_loader_aug, criterion, device, optimizer=ft_optimizer, batch_update_interval=batch_update_interval
            ):
                train_loss = batch_info["loss"]
                train_acc = batch_info["acc"]
                yield _build_metadata(
                    "batch_progress",
                    epoch,
                    phase="train",
                    batch=batch_info["batch"],
                    total_batches=batch_info["total_batches"],
                    batch_loss=round(train_loss, 4),
                    batch_acc=round(train_acc, 4),
                )

            val_loss, val_acc = 0.0, 0.0
            for batch_info in _iter_epoch_batches(
                model, val_loader, criterion, device, optimizer=None, batch_update_interval=max(4, batch_update_interval // 2)
            ):
                val_loss = batch_info["loss"]
                val_acc = batch_info["acc"]
                yield _build_metadata(
                    "batch_progress",
                    epoch,
                    phase="val",
                    batch=batch_info["batch"],
                    total_batches=batch_info["total_batches"],
                    batch_loss=round(val_loss, 4),
                    batch_acc=round(val_acc, 4),
                )

            ft_scheduler.step(val_acc)
            improved, metadata = _record_epoch(
                epoch, train_loss, train_acc, val_loss, val_acc, ft_optimizer, "Selective Fine-Tuning"
            )
            yield metadata
            gc.collect()

            if improved:
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(
                        f"Early stopping triggered in Stage 2 after {patience} epochs without validation improvement.",
                        flush=True,
                    )
                    break


def train_model(
    data_dir: str | Path = DATA_DIR,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    checkpoint_path: str | Path = BEST_MODEL_PATH,
    resume: bool = False,
    progress_callback: Callable[[int, int, dict[str, list[float]]], None] | None = None,
) -> dict[str, Any]:
    """Train MobileNetV2 on TrashNet and save the best checkpoint and plots."""
    final_metadata: dict[str, Any] = {}
    for metadata in iter_train_epochs(
        data_dir=data_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        checkpoint_path=checkpoint_path,
        resume=resume,
    ):
        if metadata.get("event") == "epoch_complete":
            final_metadata = metadata
            if progress_callback is not None:
                progress_callback(metadata["current_epoch"], metadata["target_epochs"], metadata["history"])

    return final_metadata


def get_training_status() -> dict[str, Any]:
    """Validate/preload existing checkpoint and read saved training history without retraining."""
    preload = preload_saved_model(BEST_MODEL_PATH)
    if not preload["loaded"]:
        return {
            "trained": False,
            "model_loaded": False,
            "status_text": preload["status_text"],
            "architecture": MODEL_ARCHITECTURE,
            "metadata": None,
        }

    metadata = None
    if TRAINING_HISTORY_PATH.exists() and TRAINING_HISTORY_PATH.is_file():
        try:
            metadata = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            metadata = None

    if metadata is None and preload["checkpoint"] is not None:
        ckpt = preload["checkpoint"]
        hist = ckpt.get("history") or {}
        metadata = {
            "architecture": ckpt.get("architecture", MODEL_ARCHITECTURE),
            "device": "cpu",
            "epochs": len(hist.get("train_loss", [])) or ckpt.get("epoch", 0),
            "best_epoch": int(ckpt.get("best_epoch", ckpt.get("epoch", 0))),
            "best_val_accuracy": round(float(ckpt.get("best_val_accuracy", ckpt.get("val_accuracy", 0.0))), 4),
            "best_val_loss": round(float(ckpt.get("best_val_loss", ckpt.get("val_loss", 0.0))), 4),
            "history": hist,
        }

    return {
        "trained": True,
        "model_loaded": True,
        "status_text": preload["status_text"],
        "architecture": MODEL_ARCHITECTURE,
        "metadata": metadata,
    }


def main() -> None:
    """CLI entry point for training the MobileNetV2 waste classifier."""
    parser = argparse.ArgumentParser(description="Train MobileNetV2 on the TrashNet dataset.")
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--resume", action="store_true", help="Resume from saved checkpoint if available")
    args = parser.parse_args()

    result = train_model(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        resume=args.resume,
    )
    print(
        f"Training complete. Best epoch: {result['best_epoch']}, "
        f"Best Val Accuracy: {result['best_val_accuracy'] * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
