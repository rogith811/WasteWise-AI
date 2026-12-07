"""Gradio dashboard layout and backend integration for all six PS 5.2 sections."""

from __future__ import annotations

import utils.config  # noqa: F401 - configure MPLCONFIGDIR before matplotlib
import hashlib
from pathlib import Path
import shutil
import threading
from typing import Any, Generator

import pandas as pd
import gradio as gr

from dashboard.components import (
    build_classification_report_html,
    build_header_html,
    build_kpi_cards_html,
    build_prediction_card_html,
    build_section_heading,
    build_sidebar_status_html,
    build_status_banner,
)
from src.dataset import (
    create_data_splits,
    get_first_sample_path,
    get_sample_images,
    plot_class_distribution,
    scan_dataset,
)
from src.evaluate import evaluate_model, get_evaluation_status
from src.model import preload_saved_model
from src.predict import predict_waste_category
from src.preprocessing import (
    cache_preprocessed_result,
    get_cached_preprocessed,
    get_shared_image_reference,
    preprocess_image_cv2,
    set_shared_image_reference,
)
from src.storage import (
    S3StorageError,
    ensure_local_dataset_file,
    get_default_dataset_source,
    is_registered_s3_path,
    is_s3_uri,
)
from src.train import get_training_status, iter_train_epochs
from utils.config import (
    BEST_MODEL_PATH,
    CATEGORIES,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DISPLAY_CLASS_LIST,
    IDX_TO_CLASS,
    MODEL_ARCHITECTURE,
    TRAINING_LOSS_PLOT_PATH,
    UPLOADS_CACHE_DIR,
    VALIDATION_LOSS_PLOT_PATH,
)


_TRAINING_LOCK = threading.Lock()
_WORKFLOW_LOCK = threading.Lock()
_WORKFLOW_STAGES: dict[str, str] = {
    "dataset": "Waiting",
    "preprocessing": "Waiting",
    "training": "Waiting",
    "evaluation": "Waiting",
    "classification": "Waiting",
}


def _set_workflow_stages(**updates: str) -> dict[str, str]:
    """Thread-safely update workflow stage statuses (Waiting | Processing | Completed | Failed)."""
    with _WORKFLOW_LOCK:
        for key, value in updates.items():
            if key in _WORKFLOW_STAGES:
                _WORKFLOW_STAGES[key] = value
        return dict(_WORKFLOW_STAGES)


def _get_workflow_stages() -> dict[str, str]:
    with _WORKFLOW_LOCK:
        return dict(_WORKFLOW_STAGES)


def _mark_processing_stages_failed() -> None:
    """Ensure no workflow stage remains stuck on 'Processing' if an operation aborts or fails."""
    with _WORKFLOW_LOCK:
        for key, value in _WORKFLOW_STAGES.items():
            if value == "Processing":
                _WORKFLOW_STAGES[key] = "Failed"


def _persist_uploaded_image(uploaded_path: str | Path) -> Path:
    """Copy a Gradio temporary upload into UPLOADS_CACHE_DIR while preserving exact filename."""
    src = Path(uploaded_path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Uploaded temporary image not found: {src}")
    try:
        src_resolved = src.resolve()
        uploads_root = UPLOADS_CACHE_DIR.resolve()
        if uploads_root in src_resolved.parents:
            return src_resolved
    except Exception:
        pass
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    dest_dir = UPLOADS_CACHE_DIR / digest
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if not dest.exists() or dest.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dest)
    return dest.resolve()


def _attach_safe_image_preprocess(img_component: gr.Image) -> gr.Image:
    """Guard gr.Image(type='filepath') against stale /tmp/gradio paths after server restarts."""
    orig_preprocess = img_component.preprocess

    def _safe_preprocess(payload: Any) -> Any:
        if payload is not None and getattr(payload, "path", None):
            url = getattr(payload, "url", None) or ""
            if not str(url).startswith("data:"):
                p = Path(str(payload.path))
                if not p.exists():
                    if is_registered_s3_path(p):
                        try:
                            ensure_local_dataset_file(p)
                        except Exception:
                            return None
                    else:
                        return None
        try:
            return orig_preprocess(payload)
        except FileNotFoundError:
            return None

    img_component.preprocess = _safe_preprocess  # type: ignore[method-assign]
    return img_component


def _init_workflow_stages(data_dir: str | Path = DATA_DIR) -> dict[str, str]:
    """Initialize workflow stage indicators from real backend state at startup."""
    ds_info = scan_dataset(data_dir)
    tr_status = get_training_status()
    ev_status = get_evaluation_status()
    prep_path = get_shared_image_reference().get("preprocessed_image_path")
    return _set_workflow_stages(
        dataset="Completed" if ds_info.get("loaded") else "Waiting",
        preprocessing="Completed" if (prep_path and Path(prep_path).exists()) else "Waiting",
        training="Completed" if tr_status.get("trained") else "Waiting",
        evaluation="Completed" if ev_status.get("evaluated") else "Waiting",
        classification="Waiting",
    )


def _resolve_dataset_source_input(dataset_path_str: str | Path | None) -> str:
    """Resolve user/state dataset source without corrupting s3:// URIs via Path()."""
    if dataset_path_str is None:
        return get_default_dataset_source()
    raw = str(dataset_path_str).strip()
    if not raw:
        return get_default_dataset_source()
    if is_s3_uri(raw):
        return raw
    return str(Path(raw))


def _dataset_matches_saved_model(dataset_info: dict[str, Any]) -> tuple[bool, str]:
    """Return (matches, reason) where reason is 'unchanged', 'missing', or 'changed'."""
    tr_status = get_training_status()
    if not tr_status.get("trained"):
        return False, "missing"

    meta = tr_status.get("metadata") or {}
    if not meta:
        return False, "changed"

    saved_raw = str(meta.get("data_dir", str(DATA_DIR))).strip()
    current_raw = str(dataset_info["data_dir"]).strip()
    try:
        saved_dir = saved_raw if is_s3_uri(saved_raw) else str(Path(saved_raw).resolve())
        current_dir = current_raw if is_s3_uri(current_raw) else str(Path(current_raw).resolve())
    except Exception:
        return False, "changed"

    saved_total = (meta.get("split_counts") or {}).get("total")
    if saved_total is not None and int(saved_total) != int(dataset_info.get("total_images", -1)):
        return False, "changed"

    saved_counts = meta.get("category_counts")
    if isinstance(saved_counts, dict) and saved_counts != dataset_info.get("raw_counts"):
        return False, "changed"

    if saved_dir != current_dir:
        # Allow seamless migration of the default dataset between local DATA_DIR and S3 when counts match identically
        if not (is_s3_uri(current_dir) and not is_s3_uri(saved_dir) and Path(saved_raw).name == DATA_DIR.name):
            return False, "changed"

    return True, "unchanged"


def _refresh_sidebar_status(data_dir: str | Path | None = None) -> str:
    active_dir = data_dir or get_shared_image_reference().get("dataset_dir") or get_default_dataset_source()
    dataset_info = scan_dataset(active_dir)
    train_status = get_training_status()
    eval_status = get_evaluation_status()
    return build_sidebar_status_html(
        dataset_info,
        train_status,
        eval_status,
        workflow_stages=_get_workflow_stages(),
    )


def _load_dataset_section(dataset_path_str: str) -> tuple[str, str, pd.DataFrame, Any, list]:
    target_path = _resolve_dataset_source_input(dataset_path_str)
    info = scan_dataset(target_path)

    if not info["loaded"]:
        empty_df = pd.DataFrame(
            [{"Category": cat, "Image Count": info["counts"].get(cat, 0), "Share (%)": 0.0} for cat in DISPLAY_CLASS_LIST]
        )
        empty_cards = build_kpi_cards_html(
            [
                {"label": "Dataset Status", "value": "Dataset not loaded", "sub": info["message"], "warn": True},
                {"label": "Total Images", "value": str(info["total_images"]), "sub": "Check folder path", "warn": True},
            ]
        )
        return (
            build_status_banner(info["message"], variant="error"),
            empty_cards,
            empty_df,
            None,
            [],
        )

    splits = create_data_splits(target_path)
    split_counts = splits["split_counts"]
    total = info["total_images"]

    rows = []
    for cat in DISPLAY_CLASS_LIST:
        count = info["counts"][cat]
        pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        rows.append({"Category": cat, "Image Count": count, "Share (%)": pct})
    df = pd.DataFrame(rows)

    cards = build_kpi_cards_html(
        [
            {"label": "Total Images", "value": f"{total:,}", "sub": info["license_info"]},
            {"label": "Training Split (70%)", "value": f"{split_counts['train']:,}", "sub": "Stratified train set"},
            {"label": "Validation Split (15%)", "value": f"{split_counts['val']:,}", "sub": "Stratified validation set"},
            {"label": "Testing Split (15%)", "value": f"{split_counts['test']:,}", "sub": "Held-out evaluation set"},
        ]
    )

    dist_fig = plot_class_distribution(info["counts"])
    gallery = get_sample_images(target_path, per_class=1)
    return (
        build_status_banner(info["message"], variant="success"),
        cards,
        df,
        dist_fig,
        gallery,
    )


def _clean_ui_status_text(text: str) -> str:
    """Remove internal model/library names from user-facing status text."""
    return (
        text.replace("MobileNetV2, ", "")
        .replace("MobileNetV2", "Deep Learning Model")
        .replace("ImageNet", "standard")
    )


def _run_preprocessing_demo(image_path: str | None) -> tuple[Any, Any, str, str]:
    if not image_path:
        _set_workflow_stages(preprocessing="Waiting")
        return (
            None,
            None,
            build_kpi_cards_html(
                [{"label": "Preprocessing Status", "value": "Waiting for image", "sub": "Select from dataset or upload JPG/PNG", "warn": True}]
            ),
            build_status_banner("Please select a dataset image or upload an image to run preprocessing.", variant="neutral"),
        )

    _set_workflow_stages(preprocessing="Processing")
    try:
        if isinstance(image_path, (str, Path)) and not is_registered_s3_path(image_path):
            p = Path(image_path)
            if not p.exists() or not p.is_file():
                _set_workflow_stages(preprocessing="Waiting")
                return (
                    None,
                    None,
                    build_kpi_cards_html(
                        [
                            {
                                "label": "Preprocessing Status",
                                "value": "Image unavailable",
                                "sub": "Please re-select a dataset image or upload again",
                                "warn": True,
                            }
                        ]
                    ),
                    build_status_banner(
                        "The temporary image file is no longer available on disk (for example after a server restart). "
                        "Please re-select a dataset image or upload a new image.",
                        variant="error",
                    ),
                )
        result = preprocess_image_cv2(image_path, training=False)
        cache_preprocessed_result(image_path, result)
        _set_workflow_stages(preprocessing="Completed")
        orig_h, orig_w, orig_c = result["original_dims"]
        res_h, res_w, res_c = result["resized_dims"]
        cards = build_kpi_cards_html(
            [
                {"label": "Original Dimensions", "value": f"{orig_w} x {orig_h} x {orig_c}", "sub": "Width x Height x Channels"},
                {"label": "Resized Dimensions", "value": f"{res_w} x {res_h} x {res_c}", "sub": "Standardized RGB resize"},
                {"label": "Input Shape", "value": str(result["tensor_shape"]), "sub": "Normalized model input"},
                {
                    "label": "Normalized Range",
                    "value": f"[{result['tensor_min']:.2f}, {result['tensor_max']:.2f}]",
                    "sub": "Cached for classification",
                },
            ]
        )
        return (
            result["original_rgb"],
            result["preprocessed_preview"],
            cards,
            build_status_banner(
                f"{_clean_ui_status_text(result['status'])} Saved in shared cache for Waste Image Classification.",
                variant="success",
            ),
        )
    except Exception as exc:
        _set_workflow_stages(preprocessing="Failed")
        return (
            None,
            None,
            build_kpi_cards_html(
                [{"label": "Preprocessing Status", "value": "Failed", "sub": str(exc), "warn": True}]
            ),
            build_status_banner(f"Preprocessing error: {exc}", variant="error"),
        )


def _on_select_prep_dataset_image(selected_path: str | None) -> tuple[str | None, Any, Any, str, str, str]:
    if not selected_path:
        orig, prep, cards, banner = _run_preprocessing_demo(None)
        return None, orig, prep, cards, banner, _refresh_sidebar_status()
    orig, prep, cards, banner = _run_preprocessing_demo(selected_path)
    return selected_path, orig, prep, cards, banner, _refresh_sidebar_status()


def _run_preprocessing_with_status(image_path: str | None) -> tuple[Any, Any, str, str, str]:
    orig, prep, cards, banner = _run_preprocessing_demo(image_path)
    return orig, prep, cards, banner, _refresh_sidebar_status()


def _load_sample_for_preprocessing() -> tuple[str | None, Any, Any, str, str, str]:
    active_dir = get_shared_image_reference().get("dataset_dir") or DATA_DIR
    sample_path = get_first_sample_path(active_dir)
    if sample_path is None:
        _set_workflow_stages(preprocessing="Failed")
        return (
            None,
            None,
            None,
            build_kpi_cards_html(
                [{"label": "Sample Image", "value": "Unavailable", "sub": "Dataset not loaded", "warn": True}]
            ),
            build_status_banner("Dataset not loaded. Cannot load sample image.", variant="error"),
            _refresh_sidebar_status(),
        )
    resolved = str(sample_path.resolve())
    orig, prep, cards, banner = _run_preprocessing_demo(resolved)
    return resolved, orig, prep, cards, banner, _refresh_sidebar_status()


def _history_to_dataframe(history: dict[str, list[float]] | None) -> pd.DataFrame:
    if not history or not history.get("train_loss"):
        return pd.DataFrame(columns=["Epoch", "Train Loss", "Val Loss", "Train Acc (%)", "Val Acc (%)"])
    rows = []
    for idx in range(len(history["train_loss"])):
        rows.append(
            {
                "Epoch": idx + 1,
                "Train Loss": round(history["train_loss"][idx], 4),
                "Val Loss": round(history["val_loss"][idx], 4),
                "Train Acc (%)": round(history["train_acc"][idx] * 100.0, 2),
                "Val Acc (%)": round(history["val_acc"][idx] * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def _initial_training_state() -> tuple[str, str, pd.DataFrame, Any, Any]:
    status = get_training_status()
    if not status["trained"]:
        cards = build_kpi_cards_html(
            [
                {"label": "Classification Model", "value": "Deep Learning", "sub": "6 waste categories"},
                {"label": "Training Status", "value": "Model not trained", "sub": "Click Start Training to train", "warn": True},
            ]
        )
        return (
            build_status_banner("Training has not been started yet.", variant="neutral"),
            cards,
            _history_to_dataframe(None),
            None,
            None,
        )

    meta = status.get("metadata") or {}
    history = meta.get("history")
    cards = build_kpi_cards_html(
        [
            {"label": "Classification Model", "value": "Deep Learning", "sub": "6 waste categories"},
            {"label": "Epochs Completed", "value": str(meta.get("epochs", "-")), "sub": f"Best epoch: {meta.get('best_epoch', '-')}"},
            {"label": "Best Val Accuracy", "value": f"{meta.get('best_val_accuracy', 0.0) * 100:.2f}%", "sub": f"Best Val Loss: {meta.get('best_val_loss', 0.0):.4f}"},
            {"label": "Saved Model", "value": "Model Loaded", "sub": "Ready for inference"},
        ]
    )
    train_plot = str(TRAINING_LOSS_PLOT_PATH) if TRAINING_LOSS_PLOT_PATH.exists() else None
    val_plot = str(VALIDATION_LOSS_PLOT_PATH) if VALIDATION_LOSS_PLOT_PATH.exists() else None
    return (
        build_status_banner(_clean_ui_status_text(status["status_text"]), variant="success"),
        cards,
        _history_to_dataframe(history),
        train_plot,
        val_plot,
    )


def _evaluate_and_format(data_dir: str | Path) -> tuple[str, str, Any, str]:
    """Run held-out test evaluation and format UI outputs without locking."""
    _set_workflow_stages(evaluation="Processing")
    metrics = evaluate_model(data_dir=data_dir, checkpoint_path=BEST_MODEL_PATH)
    _set_workflow_stages(evaluation="Completed")
    cards = build_kpi_cards_html(
        [
            {"label": "Test Accuracy", "value": f"{metrics['accuracy'] * 100:.2f}%", "sub": f"Test images: {metrics['test_samples']}"},
            {"label": "Macro Precision", "value": f"{metrics['precision_macro'] * 100:.2f}%", "sub": f"Weighted: {metrics['precision_weighted'] * 100:.2f}%"},
            {"label": "Macro Recall", "value": f"{metrics['recall_macro'] * 100:.2f}%", "sub": f"Weighted: {metrics['recall_weighted'] * 100:.2f}%"},
            {"label": "Macro F1-Score", "value": f"{metrics['f1_macro'] * 100:.2f}%", "sub": f"Weighted: {metrics['f1_weighted'] * 100:.2f}%"},
        ]
    )
    return (
        build_status_banner(
            f"Evaluation completed on {metrics['test_samples']} held-out test images (Accuracy: {metrics['accuracy'] * 100:.2f}%).",
            variant="success",
        ),
        cards,
        str(CONFUSION_MATRIX_PATH),
        build_classification_report_html(metrics["classification_report"]),
    )


def _run_training_stream(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    resume_checkpoint: bool = False,
    auto_evaluate: bool = True,
    progress: gr.Progress = gr.Progress(),
) -> Generator[tuple[str, str, Any, Any, Any, str, str, Any, str, str], None, None]:
    """Train the classification model sequentially and automatically run evaluation upon completion."""
    if not _TRAINING_LOCK.acquire(blocking=False):
        yield (
            build_status_banner(
                "Another operation (training or evaluation) is already running. Please wait for it to finish.",
                variant="error",
            ),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            _refresh_sidebar_status(),
        )
        return

    resolved_dir = get_shared_image_reference().get("dataset_dir") or get_default_dataset_source()
    try:
        dataset_info = scan_dataset(resolved_dir)
        if not dataset_info["loaded"]:
            _set_workflow_stages(training="Failed")
            err_banner = build_status_banner(f"Cannot start training: {dataset_info['message']}", variant="error")
            cards = build_kpi_cards_html(
                [{"label": "Training Status", "value": "Failed", "sub": dataset_info["message"], "warn": True}]
            )
            yield (
                err_banner,
                cards,
                _history_to_dataframe(None),
                None,
                None,
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                _refresh_sidebar_status(resolved_dir),
            )
            return

        epochs_int = int(epochs)
        batch_int = int(batch_size)
        lr_float = float(learning_rate)
        _set_workflow_stages(training="Processing", evaluation="Waiting" if auto_evaluate else _get_workflow_stages()["evaluation"])

        init_cards = build_kpi_cards_html(
            [
                {"label": "Classification Model", "value": "Deep Learning", "sub": "Initializing training"},
                {"label": "Target Epochs", "value": str(epochs_int), "sub": f"Batch size: {batch_int}, LR: {lr_float}"},
            ]
        )
        progress(0.0, desc="Initializing training...")
        yield (
            build_status_banner(
                f"{'Resuming' if resume_checkpoint else 'Starting'} model training for {epochs_int} total epochs...",
                variant="neutral",
            ),
            init_cards,
            gr.update() if resume_checkpoint else _history_to_dataframe(None),
            gr.update() if resume_checkpoint else None,
            gr.update() if resume_checkpoint else None,
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            _refresh_sidebar_status(resolved_dir),
        )

        final_meta: dict[str, Any] = {}
        for meta in iter_train_epochs(
            data_dir=resolved_dir,
            epochs=epochs_int,
            batch_size=batch_int,
            learning_rate=lr_float,
            checkpoint_path=BEST_MODEL_PATH,
            resume=bool(resume_checkpoint),
        ):
            event = meta.get("event")
            epoch = meta["current_epoch"]
            history = meta["history"]

            if event == "batch_progress":
                phase = meta.get("phase", "train")
                batch = int(meta.get("batch", 0))
                total_batches = max(1, int(meta.get("total_batches", 1)))
                batch_loss = float(meta.get("batch_loss", 0.0))
                batch_acc = float(meta.get("batch_acc", 0.0))

                if phase in ("extract_train", "extract_val"):
                    phase_label = (
                        "Preparing Training Features"
                        if phase == "extract_train"
                        else "Preparing Validation Features"
                    )
                    overall = min(0.45, (batch / total_batches) * (0.35 if phase == "extract_train" else 0.10) + (0.0 if phase == "extract_train" else 0.35))
                    progress(overall, desc=f"{phase_label}: batch {batch}/{total_batches}")
                    batch_cards = build_kpi_cards_html(
                        [
                            {"label": "Classification Model", "value": "Deep Learning", "sub": "Feature preparation"},
                            {"label": "Preparation", "value": f"Batch {batch} / {total_batches}", "sub": phase_label},
                            {"label": "Batch Size", "value": str(batch_int), "sub": "Memory-optimized processing"},
                            {"label": "Target Epochs", "value": str(epochs_int), "sub": "With early stopping"},
                        ]
                    )
                    yield (
                        build_status_banner(
                            f"{phase_label} — batch {batch}/{total_batches}...",
                            variant="neutral",
                        ),
                        batch_cards,
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                    )
                    continue

                if phase == "init":
                    progress(0.05, desc="Preparing model weights and training batches...")
                    batch_cards = build_kpi_cards_html(
                        [
                            {"label": "Classification Model", "value": "Deep Learning", "sub": "Preparing backbone & splits"},
                            {"label": "Active Epoch", "value": f"Epoch 1 / {epochs_int}", "sub": f"Batches per epoch: {total_batches}"},
                            {"label": "Batch Size", "value": str(batch_int), "sub": "Memory-optimized streaming"},
                            {"label": "Target Epochs", "value": str(epochs_int), "sub": "With early stopping"},
                        ]
                    )
                    yield (
                        build_status_banner(
                            f"Initializing model weights and preparing {total_batches} training batches (batch size {batch_int})...",
                            variant="neutral",
                        ),
                        batch_cards,
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                    )
                    continue

                if phase == "head_train":
                    phase_label = "Training (Frozen Backbone)"
                    frac_epoch = (batch / total_batches) * 0.8
                elif phase == "train":
                    phase_label = "Fine-Tuning"
                    frac_epoch = (batch / total_batches) * 0.8
                else:
                    phase_label = "Validating"
                    frac_epoch = 0.8 + (batch / total_batches) * 0.2
                overall = min(0.95, ((epoch - 1) + frac_epoch) / max(1, epochs_int))
                progress(overall, desc=f"Epoch {epoch}/{epochs_int} - {phase_label} batch {batch}/{total_batches}")

                batch_cards = build_kpi_cards_html(
                    [
                        {"label": "Classification Model", "value": "Deep Learning", "sub": "6 waste categories"},
                        {"label": "Active Epoch", "value": f"Epoch {epoch} / {epochs_int}", "sub": f"{phase_label} batch {batch}/{total_batches}"},
                        {"label": f"Running {phase_label} Loss", "value": f"{batch_loss:.4f}", "sub": f"Batch size: {batch_int}"},
                        {"label": f"Running {phase_label} Acc", "value": f"{batch_acc * 100:.2f}%", "sub": f"Best Val Acc so far: {meta['best_val_accuracy'] * 100:.2f}%"},
                    ]
                )
                yield (
                    build_status_banner(
                        f"Epoch {epoch}/{epochs_int} — {phase_label} batch {batch}/{total_batches} | Loss: {batch_loss:.4f} | Acc: {batch_acc * 100:.2f}%",
                        variant="neutral",
                    ),
                    batch_cards,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
                continue

            final_meta = meta
            if history.get("train_loss"):
                train_loss = history["train_loss"][-1]
                train_acc = history["train_acc"][-1]
                val_loss = history["val_loss"][-1]
                val_acc = history["val_acc"][-1]
                best_epoch = meta["best_epoch"]
                progress(min(0.95, epoch / max(1, epochs_int)), desc=f"Completed Epoch {epoch}/{epochs_int}")

                progress_cards = build_kpi_cards_html(
                    [
                        {"label": "Classification Model", "value": "Deep Learning", "sub": "6 waste categories"},
                        {"label": "Progress", "value": f"Epoch {epoch} / {epochs_int}", "sub": f"Best epoch so far: {best_epoch}"},
                        {"label": "Latest Train Acc", "value": f"{train_acc * 100:.2f}%", "sub": f"Train Loss: {train_loss:.4f}"},
                        {"label": "Latest Val Acc", "value": f"{val_acc * 100:.2f}%", "sub": f"Val Loss: {val_loss:.4f}"},
                    ]
                )
                yield (
                    build_status_banner(
                        f"Epoch {epoch}/{epochs_int} complete — Train Acc: {train_acc * 100:.2f}%, Val Acc: {val_acc * 100:.2f}%",
                        variant="neutral",
                    ),
                    progress_cards,
                    _history_to_dataframe(history),
                    str(TRAINING_LOSS_PLOT_PATH),
                    str(VALIDATION_LOSS_PLOT_PATH),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    _refresh_sidebar_status(resolved_dir),
                )

        if not final_meta or not (final_meta.get("history") or {}).get("train_loss"):
            raise RuntimeError("Training ended before any epoch completed.")

        _set_workflow_stages(training="Completed")
        final_cards = build_kpi_cards_html(
            [
                {"label": "Classification Model", "value": "Deep Learning", "sub": "6 waste categories"},
                {"label": "Epochs Completed", "value": str(final_meta.get("epochs", epochs_int)), "sub": f"Best epoch: {final_meta.get('best_epoch', '-')}"},
                {"label": "Best Val Accuracy", "value": f"{final_meta.get('best_val_accuracy', 0.0) * 100:.2f}%", "sub": f"Best Val Loss: {final_meta.get('best_val_loss', 0.0):.4f}"},
                {"label": "Saved Model", "value": "Model Loaded", "sub": "Ready for classification"},
            ]
        )

        ev_status_upd, ev_cards_upd, ev_cm_upd, ev_rep_upd = gr.update(), gr.update(), gr.update(), gr.update()
        eval_note = ""
        if auto_evaluate:
            progress(0.96, desc="Running automatic test evaluation...")
            _set_workflow_stages(evaluation="Processing")
            yield (
                build_status_banner(
                    f"Training complete (Best Val Acc: {final_meta.get('best_val_accuracy', 0.0) * 100:.2f}%). Automatically evaluating on held-out test set...",
                    variant="neutral",
                ),
                final_cards,
                _history_to_dataframe(final_meta.get("history")),
                str(TRAINING_LOSS_PLOT_PATH),
                str(VALIDATION_LOSS_PLOT_PATH),
                build_status_banner("Automatically evaluating newly trained model on held-out test set...", variant="neutral"),
                gr.update(),
                gr.update(),
                gr.update(),
                _refresh_sidebar_status(resolved_dir),
            )
            try:
                ev_status_upd, ev_cards_upd, ev_cm_upd, ev_rep_upd = _evaluate_and_format(resolved_dir)
                eval_note = " Automatic test evaluation completed."
            except Exception as eval_exc:
                _set_workflow_stages(evaluation="Failed")
                ev_status_upd = build_status_banner(f"Automatic evaluation error: {eval_exc}", variant="error")
                eval_note = f" Automatic evaluation failed: {eval_exc}"

        progress(1.0, desc="Training & evaluation complete")
        yield (
            build_status_banner(
                f"Training finished successfully. Best Val Accuracy: {final_meta.get('best_val_accuracy', 0.0) * 100:.2f}% (Epoch {final_meta.get('best_epoch', '-')}).{eval_note}",
                variant="success",
            ),
            final_cards,
            _history_to_dataframe(final_meta.get("history")),
            str(TRAINING_LOSS_PLOT_PATH),
            str(VALIDATION_LOSS_PLOT_PATH),
            ev_status_upd,
            ev_cards_upd,
            ev_cm_upd,
            ev_rep_upd,
            _refresh_sidebar_status(resolved_dir),
        )
    except Exception as exc:
        _mark_processing_stages_failed()
        err_cards = build_kpi_cards_html(
            [{"label": "Training Status", "value": "Training Failed", "sub": str(exc), "warn": True}]
        )
        yield (
            build_status_banner(f"Training error: {exc}", variant="error"),
            err_cards,
            _history_to_dataframe(None),
            None,
            None,
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            _refresh_sidebar_status(resolved_dir),
        )
    finally:
        _mark_processing_stages_failed()
        _TRAINING_LOCK.release()


def _initial_evaluation_state() -> tuple[str, str, Any, str]:
    status = get_evaluation_status()
    if not status["evaluated"]:
        cards = build_kpi_cards_html(
            [{"label": "Evaluation Status", "value": "Model not evaluated", "sub": "Run evaluation on held-out test split", "warn": True}]
        )
        return (
            build_status_banner("Evaluation has not been run yet.", variant="neutral"),
            cards,
            None,
            build_classification_report_html("No classification report generated yet."),
        )

    metrics = status["metrics"] or {}
    cards = build_kpi_cards_html(
        [
            {"label": "Test Accuracy", "value": f"{metrics.get('accuracy', 0.0) * 100:.2f}%", "sub": f"Test images: {metrics.get('test_samples', 0)}"},
            {"label": "Macro Precision", "value": f"{metrics.get('precision_macro', 0.0) * 100:.2f}%", "sub": f"Weighted: {metrics.get('precision_weighted', 0.0) * 100:.2f}%"},
            {"label": "Macro Recall", "value": f"{metrics.get('recall_macro', 0.0) * 100:.2f}%", "sub": f"Weighted: {metrics.get('recall_weighted', 0.0) * 100:.2f}%"},
            {"label": "Macro F1-Score", "value": f"{metrics.get('f1_macro', 0.0) * 100:.2f}%", "sub": f"Weighted: {metrics.get('f1_weighted', 0.0) * 100:.2f}%"},
        ]
    )
    cm_img = str(CONFUSION_MATRIX_PATH) if CONFUSION_MATRIX_PATH.exists() else None
    report_txt = (
        CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8")
        if CLASSIFICATION_REPORT_PATH.exists()
        else metrics.get("classification_report", "")
    )
    return (
        build_status_banner(_clean_ui_status_text(status["status_text"]), variant="success"),
        cards,
        cm_img,
        build_classification_report_html(report_txt),
    )


def _run_evaluation_action() -> tuple[str, str, Any, str, str]:
    if not _TRAINING_LOCK.acquire(blocking=False):
        return (
            build_status_banner(
                "Another training or evaluation operation is already running. Please wait for it to finish.",
                variant="error",
            ),
            gr.update(),
            gr.update(),
            gr.update(),
            _refresh_sidebar_status(),
        )

    resolved_dir = get_shared_image_reference().get("dataset_dir") or get_default_dataset_source()
    try:
        ev_banner, ev_cards, ev_cm, ev_report = _evaluate_and_format(resolved_dir)
        return ev_banner, ev_cards, ev_cm, ev_report, _refresh_sidebar_status(resolved_dir)
    except Exception as exc:
        _set_workflow_stages(evaluation="Failed")
        return (
            build_status_banner(f"Evaluation error: {exc}", variant="error"),
            build_kpi_cards_html(
                [{"label": "Evaluation Status", "value": "Failed", "sub": str(exc), "warn": True}]
            ),
            gr.update(),
            gr.update(),
            _refresh_sidebar_status(resolved_dir),
        )
    finally:
        _TRAINING_LOCK.release()


def _get_dataset_image_choices(
    data_dir: str | Path = DATA_DIR,
    category_filter: str = "All Categories",
) -> tuple[str, list[tuple[str, str]], dict[str, str]]:
    """Build dropdown choices and ground-truth label mapping from the loaded dataset."""
    info = scan_dataset(data_dir)
    if not info["loaded"]:
        return (
            build_status_banner(
                f"Dataset not loaded for image selection: {info['message']} You can still upload an external image below.",
                variant="error",
            ),
            [],
            {},
        )

    choices: list[tuple[str, str]] = []
    label_map: dict[str, str] = {}
    for file_path, label_idx in info["samples"]:
        actual_label = IDX_TO_CLASS.get(int(label_idx), str(label_idx))
        resolved = str(file_path.resolve())
        label_map[resolved] = actual_label
        if category_filter == "All Categories" or actual_label == category_filter:
            choices.append((f"{actual_label} / {file_path.name}", resolved))

    banner = build_status_banner(
        f"Connected to loaded dataset ({info['total_images']:,} images across {len(CATEGORIES)} categories). "
        "Select an image from the dataset or upload an external image.",
        variant="success",
    )
    return banner, choices, label_map


def _lookup_dataset_label(image_path: str | Path | None, data_dir: str | Path) -> str | None:
    """Return the ground-truth dataset label if image_path belongs to the loaded dataset."""
    if not image_path:
        return None
    try:
        target = str(Path(image_path).resolve())
    except Exception:
        return None
    _, _, label_map = _get_dataset_image_choices(data_dir, category_filter="All Categories")
    return label_map.get(target)


def _load_dataset_and_sync(
    dataset_path_str: str,
    auto_mode: bool = True,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    progress: gr.Progress = gr.Progress(),
):
    """Load dataset and automatically execute Preprocessing -> conditional Training -> Evaluation."""
    if not _TRAINING_LOCK.acquire(blocking=False):
        yield (
            build_status_banner(
                "Another workflow operation is already running. Please wait for it to finish.",
                variant="error",
            ),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            _refresh_sidebar_status(),
        )
        return

    try:
        _set_workflow_stages(dataset="Processing")
        target_path = _resolve_dataset_source_input(dataset_path_str)
        info = scan_dataset(target_path, force_refresh=True)
        ds_banner, ds_cards, ds_df, ds_plot, ds_gallery = _load_dataset_section(target_path)

        if not info["loaded"]:
            _set_workflow_stages(dataset="Failed")
            yield (
                ds_banner, ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                build_status_banner(f"Dataset not loaded: {info['message']}", variant="error"),
                gr.update(value="All Categories"),
                gr.update(choices=[], value=None),
                gr.update(choices=[], value=None),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(),
                _refresh_sidebar_status(target_path),
            )
            return

        set_shared_image_reference(dataset_dir=target_path)
        cls_ds_banner, choices, _ = _get_dataset_image_choices(target_path, category_filter="All Categories")
        _set_workflow_stages(dataset="Completed")

        if not auto_mode:
            yield (
                ds_banner, ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                cls_ds_banner,
                gr.update(value="All Categories"),
                gr.update(choices=choices, value=None),
                gr.update(choices=choices, value=None),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(),
                _refresh_sidebar_status(target_path),
            )
            return

        # Stage 2: Automatic Image Preprocessing
        _set_workflow_stages(preprocessing="Processing")
        progress(0.15, desc="Stage 2/4: Running automatic image preprocessing...")
        yield (
            build_status_banner(f"{info['message']} Automatically starting Image Preprocessing...", variant="neutral"),
            ds_cards, ds_df, ds_plot, ds_gallery, target_path,
            cls_ds_banner,
            gr.update(value="All Categories"),
            gr.update(choices=choices, value=None),
            gr.update(choices=choices, value=None),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(),
            _refresh_sidebar_status(target_path),
        )

        sample_path = get_first_sample_path(target_path)
        if sample_path is None:
            _set_workflow_stages(preprocessing="Failed")
            yield (
                build_status_banner("Automatic workflow stopped: no valid sample image found for preprocessing.", variant="error"),
                ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                cls_ds_banner,
                gr.update(value="All Categories"),
                gr.update(choices=choices, value=None),
                gr.update(choices=choices, value=None),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(),
                _refresh_sidebar_status(target_path),
            )
            return

        resolved_sample = str(sample_path.resolve())
        p_orig, p_proc, p_cards, p_banner = _run_preprocessing_demo(resolved_sample)
        if p_orig is None:
            _set_workflow_stages(preprocessing="Failed")
            yield (
                build_status_banner("Automatic workflow stopped: preprocessing failed.", variant="error"),
                ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                cls_ds_banner,
                gr.update(value="All Categories"),
                gr.update(choices=choices, value=None),
                gr.update(choices=choices, value=resolved_sample),
                resolved_sample, p_orig, p_proc, p_cards, p_banner,
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(),
                _refresh_sidebar_status(target_path),
            )
            return

        sample_label = _lookup_dataset_label(resolved_sample, target_path)
        sample_name_html = _build_image_name_html(resolved_sample, sample_label)

        # Stage 3: Conditional Model Training
        matches_model, reason = _dataset_matches_saved_model(info)
        if reason == "unchanged" and matches_model:
            _set_workflow_stages(training="Completed")
            ev_status = get_evaluation_status()
            tr_b, tr_c, tr_d, tr_p1, tr_p2 = _initial_training_state()
            if ev_status.get("evaluated"):
                _set_workflow_stages(evaluation="Completed")
                ev_b, ev_c, ev_cm, ev_r = _initial_evaluation_state()
                progress(1.0, desc="Automatic workflow ready (saved model & evaluation reused)")
                yield (
                    build_status_banner(
                        f"Automatic workflow complete: Dataset validated ({info['total_images']:,} imgs) -> Preprocessing cached -> Saved model reused (dataset unchanged) -> Evaluation ready.",
                        variant="success",
                    ),
                    ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                    cls_ds_banner,
                    gr.update(value="All Categories"),
                    gr.update(choices=choices, value=resolved_sample),
                    gr.update(choices=choices, value=resolved_sample),
                    resolved_sample, p_orig, p_proc, p_cards, p_banner,
                    tr_b, tr_c, tr_d, tr_p1, tr_p2,
                    ev_b, ev_c, ev_cm, ev_r,
                    resolved_sample, sample_name_html,
                    _refresh_sidebar_status(target_path),
                )
                return

            # Saved model matches dataset but evaluation hasn't been run yet -> run evaluation automatically
            _set_workflow_stages(evaluation="Processing")
            progress(0.75, desc="Stage 4/4: Running automatic model evaluation...")
            yield (
                build_status_banner("Dataset & preprocessing ready; saved model reused. Running automatic Model Evaluation...", variant="neutral"),
                ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                cls_ds_banner,
                gr.update(value="All Categories"),
                gr.update(choices=choices, value=resolved_sample),
                gr.update(choices=choices, value=resolved_sample),
                resolved_sample, p_orig, p_proc, p_cards, p_banner,
                tr_b, tr_c, tr_d, tr_p1, tr_p2,
                build_status_banner("Running automatic evaluation on held-out test set...", variant="neutral"),
                gr.update(), gr.update(), gr.update(),
                resolved_sample, sample_name_html,
                _refresh_sidebar_status(target_path),
            )
            ev_b, ev_c, ev_cm, ev_r = _evaluate_and_format(target_path)
            progress(1.0, desc="Automatic workflow complete")
            yield (
                build_status_banner("Automatic workflow complete: Dataset -> Preprocessing -> Saved Model Reused -> Model Evaluated.", variant="success"),
                ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                cls_ds_banner,
                gr.update(value="All Categories"),
                gr.update(choices=choices, value=resolved_sample),
                gr.update(choices=choices, value=resolved_sample),
                resolved_sample, p_orig, p_proc, p_cards, p_banner,
                tr_b, tr_c, tr_d, tr_p1, tr_p2,
                ev_b, ev_c, ev_cm, ev_r,
                resolved_sample, sample_name_html,
                _refresh_sidebar_status(target_path),
            )
            return

        if reason == "changed":
            _set_workflow_stages(training="Waiting", evaluation="Waiting")
            warn_msg = (
                "Dataset changed relative to saved best_model.pth. Existing checkpoint preserved (not silently overwritten) — "
                "open Model Training and click Start Training to retrain on this dataset."
            )
            progress(1.0, desc="Dataset changed; awaiting explicit retrain confirmation")
            yield (
                build_status_banner(warn_msg, variant="neutral"),
                ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                cls_ds_banner,
                gr.update(value="All Categories"),
                gr.update(choices=choices, value=resolved_sample),
                gr.update(choices=choices, value=resolved_sample),
                resolved_sample, p_orig, p_proc, p_cards, p_banner,
                build_status_banner(warn_msg, variant="neutral"),
                gr.update(), gr.update(), gr.update(), gr.update(),
                build_status_banner("Evaluation waiting for retraining on the changed dataset.", variant="neutral"),
                gr.update(), gr.update(), gr.update(),
                resolved_sample, sample_name_html,
                _refresh_sidebar_status(target_path),
            )
            return

        # reason == "missing": no trained model exists -> run automatic Model Training -> Model Evaluation
        _set_workflow_stages(training="Processing", evaluation="Waiting")
        epochs_int = int(epochs)
        batch_int = int(batch_size)
        lr_float = float(learning_rate)
        progress(0.35, desc="Stage 3/4: No checkpoint found — starting automatic Model Training...")
        yield (
            build_status_banner("Dataset & preprocessing complete. Starting automatic Model Training (no saved checkpoint found)...", variant="neutral"),
            ds_cards, ds_df, ds_plot, ds_gallery, target_path,
            cls_ds_banner,
            gr.update(value="All Categories"),
            gr.update(choices=choices, value=resolved_sample),
            gr.update(choices=choices, value=resolved_sample),
            resolved_sample, p_orig, p_proc, p_cards, p_banner,
            build_status_banner(f"Automatic training started on CPU ({epochs_int} epochs)...", variant="neutral"),
            gr.update(), _history_to_dataframe(None), None, None,
            gr.update(), gr.update(), gr.update(), gr.update(),
            resolved_sample, sample_name_html,
            _refresh_sidebar_status(target_path),
        )

        final_meta: dict[str, Any] = {}
        for meta in iter_train_epochs(
            data_dir=target_path,
            epochs=epochs_int,
            batch_size=batch_int,
            learning_rate=lr_float,
            checkpoint_path=BEST_MODEL_PATH,
            resume=False,
        ):
            if meta.get("event") == "batch_progress":
                phase = meta.get("phase", "train")
                batch = int(meta.get("batch", 0))
                total_b = max(1, int(meta.get("total_batches", 1)))
                ep = meta.get("current_epoch", 1)
                if phase == "init":
                    msg = f"Automatic training: loading pretrained weights and preparing {total_b} batches..."
                    prog_desc = "Loading backbone weights..."
                else:
                    lbl = "Training" if phase in ("head_train", "train") else "Validating"
                    msg = (
                        f"Automatic Model Training: Epoch {ep}/{epochs_int} — {lbl} batch {batch}/{total_b} "
                        f"(Loss: {meta.get('batch_loss', 0.0):.4f}, Acc: {meta.get('batch_acc', 0.0) * 100:.2f}%)"
                    )
                    prog_desc = f"Auto-training Epoch {ep}/{epochs_int} batch {batch}/{total_b}"
                progress(min(0.84, 0.35 + 0.45 * ((ep - 1 + batch / total_b) / max(1, epochs_int))), desc=prog_desc)
                yield (
                    build_status_banner(msg, variant="neutral"),
                    ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                    cls_ds_banner,
                    gr.update(value="All Categories"),
                    gr.update(choices=choices, value=resolved_sample),
                    gr.update(choices=choices, value=resolved_sample),
                    resolved_sample, p_orig, p_proc, p_cards, p_banner,
                    build_status_banner(msg, variant="neutral"),
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    resolved_sample, sample_name_html,
                    _refresh_sidebar_status(target_path),
                )
            elif meta.get("event") == "epoch_complete":
                final_meta = meta
                hist = meta["history"]
                ep = meta["current_epoch"]
                progress(min(0.85, 0.35 + 0.5 * (ep / max(1, epochs_int))), desc=f"Auto-training Epoch {ep}/{epochs_int}")
                yield (
                    build_status_banner(f"Automatic Model Training: Epoch {ep}/{epochs_int} complete (Val Acc: {hist['val_acc'][-1] * 100:.2f}%)...", variant="neutral"),
                    ds_cards, ds_df, ds_plot, ds_gallery, target_path,
                    cls_ds_banner,
                    gr.update(value="All Categories"),
                    gr.update(choices=choices, value=resolved_sample),
                    gr.update(choices=choices, value=resolved_sample),
                    resolved_sample, p_orig, p_proc, p_cards, p_banner,
                    build_status_banner(f"Epoch {ep}/{epochs_int} complete — Val Acc: {hist['val_acc'][-1] * 100:.2f}%", variant="neutral"),
                    gr.update(), _history_to_dataframe(hist), str(TRAINING_LOSS_PLOT_PATH), str(VALIDATION_LOSS_PLOT_PATH),
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    resolved_sample, sample_name_html,
                    _refresh_sidebar_status(target_path),
                )

        if not final_meta or not (final_meta.get("history") or {}).get("train_loss"):
            raise RuntimeError("Automatic training ended before any epoch completed.")

        _set_workflow_stages(training="Completed", evaluation="Processing")
        tr_b, tr_c, tr_d, tr_p1, tr_p2 = _initial_training_state()
        progress(0.9, desc="Stage 4/4: Running automatic Model Evaluation...")
        ev_b, ev_c, ev_cm, ev_r = _evaluate_and_format(target_path)
        progress(1.0, desc="Automatic workflow complete")
        yield (
            build_status_banner(
                f"Automatic workflow complete: Dataset -> Preprocessing -> Model Training (Best Val: {final_meta.get('best_val_accuracy', 0.0) * 100:.2f}%) -> Model Evaluation.",
                variant="success",
            ),
            ds_cards, ds_df, ds_plot, ds_gallery, target_path,
            cls_ds_banner,
            gr.update(value="All Categories"),
            gr.update(choices=choices, value=resolved_sample),
            gr.update(choices=choices, value=resolved_sample),
            resolved_sample, p_orig, p_proc, p_cards, p_banner,
            tr_b, tr_c, tr_d, tr_p1, tr_p2,
            ev_b, ev_c, ev_cm, ev_r,
            resolved_sample, sample_name_html,
            _refresh_sidebar_status(target_path),
        )
    except Exception as exc:
        _mark_processing_stages_failed()
        yield (
            build_status_banner(f"Automatic workflow error: {exc}", variant="error"),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            build_status_banner(f"Workflow error: {exc}", variant="error"),
            gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(),
            _refresh_sidebar_status(),
        )
    finally:
        _mark_processing_stages_failed()
        _TRAINING_LOCK.release()


def _filter_dataset_images(category_filter: str, active_dir: str) -> tuple[str, Any]:
    """Filter dataset image dropdown choices by selected waste category."""
    resolved_dir = active_dir or get_shared_image_reference().get("dataset_dir") or DATA_DIR
    banner, choices, _ = _get_dataset_image_choices(resolved_dir, category_filter=category_filter)
    return banner, gr.update(choices=choices, value=None)


def _build_image_name_html(
    image_path: str | Path | None,
    actual_label: str | None = None,
) -> str:
    """Render a clean compact label showing the selected/predicted image name."""
    if not image_path:
        return ""
    name = Path(image_path).name
    label_part = f" &bull; Actual Category: <strong>{actual_label}</strong>" if actual_label else ""
    return (
        '<div class="status-banner neutral" style="margin-top:8px;margin-bottom:8px;">'
        f"<span><strong>Image Name:</strong> {name}{label_part}</span>"
        "</div>"
    )


def _classify_image_action(
    image_path: str | None = None,
    active_dir: str = str(DATA_DIR),
) -> tuple[Any, str, str, str, dict[str, float], str]:
    """Run saved model inference on the shared backend or uploaded image."""
    resolved_dir = active_dir or get_shared_image_reference().get("dataset_dir") or get_default_dataset_source()

    target_path = image_path or get_shared_image_reference().get("selected_image_path")
    if target_path and isinstance(target_path, (str, Path)) and not is_registered_s3_path(target_path):
        if not Path(target_path).exists():
            shared_fallback = get_shared_image_reference().get("selected_image_path")
            if shared_fallback and (is_registered_s3_path(shared_fallback) or Path(shared_fallback).exists()):
                target_path = shared_fallback
            else:
                _set_workflow_stages(classification="Waiting")
                return (
                    None,
                    "",
                    build_status_banner(
                        "The temporary image file is no longer available on disk (for example after a server restart). "
                        "Please re-select a dataset image or upload a new image.",
                        variant="error",
                    ),
                    "",
                    {},
                    _refresh_sidebar_status(resolved_dir),
                )

    if not target_path:
        _set_workflow_stages(classification="Waiting")
        return (
            gr.update(),
            "",
            build_status_banner(
                "Please select an image from the loaded dataset, load a preprocessed image, or upload an image, then click Predict.",
                variant="neutral",
            ),
            "",
            {},
            _refresh_sidebar_status(resolved_dir),
        )

    _set_workflow_stages(classification="Processing")
    filename = Path(target_path).name
    actual_label = _lookup_dataset_label(target_path, resolved_dir)
    image_name_html = _build_image_name_html(target_path, actual_label)

    try:
        res = predict_waste_category(target_path, checkpoint_path=BEST_MODEL_PATH)
        probs = res["probabilities"]
        prep_note = (
            "Reused cached preprocessed image"
            if res.get("used_cached_preprocessing")
            else "Applied image preprocessing pipeline"
        )
        source_note = f"Actual: {actual_label}" if actual_label else "External upload"
        _set_workflow_stages(preprocessing="Completed", classification="Completed")
        return (
            str(target_path),
            image_name_html,
            build_status_banner(
                f"Prediction complete for {filename} ({source_note} • {prep_note}).",
                variant="success",
            ),
            build_prediction_card_html(
                res["predicted_category"],
                res["confidence"],
                res["architecture"],
                filename=filename,
                actual_label=actual_label,
                preprocessing_note=prep_note,
            ),
            probs,
            _refresh_sidebar_status(resolved_dir),
        )
    except Exception as exc:
        _set_workflow_stages(classification="Failed")
        meta_note = f" Image: {filename} (Actual label: {actual_label})." if actual_label else ""
        return (
            str(target_path) if Path(target_path).exists() else gr.update(),
            image_name_html if Path(target_path).exists() else "",
            build_status_banner(f"Classification error: {exc}.{meta_note}", variant="error"),
            "",
            {},
            _refresh_sidebar_status(resolved_dir),
        )


def _on_select_dataset_image(
    selected_path: str | None,
    active_dir: str,
    auto_mode: bool = True,
) -> tuple[Any, str, str, str, dict[str, float], str]:
    """Store selected dataset image in shared backend state and auto-classify in automatic mode."""
    resolved_dir = active_dir or get_shared_image_reference().get("dataset_dir") or get_default_dataset_source()
    if not selected_path:
        _set_workflow_stages(classification="Waiting")
        return (
            None,
            "",
            build_status_banner("Select an image from the loaded dataset above or upload an external image.", variant="neutral"),
            "",
            {},
            _refresh_sidebar_status(resolved_dir),
        )

    file_obj = Path(selected_path)
    actual_label = _lookup_dataset_label(selected_path, resolved_dir)
    try:
        if is_registered_s3_path(file_obj):
            file_obj = ensure_local_dataset_file(file_obj)
    except S3StorageError as exc:
        _set_workflow_stages(classification="Failed")
        return (
            None,
            "",
            build_status_banner(f"Failed to retrieve image from Amazon S3: {exc}", variant="error"),
            "",
            {},
            _refresh_sidebar_status(resolved_dir),
        )

    if not file_obj.exists() or not file_obj.is_file():
        _set_workflow_stages(classification="Failed")
        return (
            None,
            "",
            build_status_banner(f"Selected dataset image not found: {selected_path}", variant="error"),
            "",
            {},
            _refresh_sidebar_status(resolved_dir),
        )

    set_shared_image_reference(image_path=file_obj, dataset_dir=resolved_dir)
    if auto_mode:
        return _classify_image_action(str(file_obj), resolved_dir)

    image_name_html = _build_image_name_html(file_obj, actual_label)
    cached_note = "Preprocessed image cached; click Predict." if get_cached_preprocessed(file_obj) is not None else "Ready; click Predict."
    _set_workflow_stages(classification="Waiting")
    return (
        str(file_obj),
        image_name_html,
        build_status_banner(f"Selected {file_obj.name} ({actual_label or 'Dataset'}). {cached_note}", variant="neutral"),
        "",
        {},
        _refresh_sidebar_status(resolved_dir),
    )


def _use_last_preprocessed_image(
    active_dir: str,
    auto_mode: bool = True,
) -> tuple[Any, Any, str, str, str, dict[str, float], str]:
    """Pull the last preprocessed image from shared backend state and auto-classify in automatic mode."""
    shared = get_shared_image_reference()
    prep_path = shared.get("preprocessed_image_path")
    resolved_dir = active_dir or shared.get("dataset_dir") or get_default_dataset_source()
    if prep_path and is_registered_s3_path(prep_path):
        try:
            prep_path = str(ensure_local_dataset_file(prep_path))
        except S3StorageError:
            pass
    if not prep_path or not Path(prep_path).exists():
        return (
            gr.update(),
            None,
            "",
            build_status_banner(
                "No preprocessed image is cached yet. Preprocess an image in Image Preprocessing first, or select a dataset image above.",
                variant="neutral",
            ),
            "",
            {},
            _refresh_sidebar_status(resolved_dir),
        )

    set_shared_image_reference(image_path=prep_path, dataset_dir=resolved_dir)
    actual_label = _lookup_dataset_label(prep_path, resolved_dir)
    resolved = str(Path(prep_path).resolve())
    ds_dropdown_val = resolved if actual_label is not None else None
    if auto_mode:
        img_out, name_html, status_html, pred_html, probs, sb = _classify_image_action(resolved, resolved_dir)
        return gr.update(value=ds_dropdown_val), img_out, name_html, status_html, pred_html, probs, sb

    image_name_html = _build_image_name_html(resolved, actual_label)
    return (
        gr.update(value=ds_dropdown_val),
        resolved,
        image_name_html,
        build_status_banner(
            f"Loaded preprocessed image {Path(resolved).name} — click Predict to classify.",
            variant="success",
        ),
        "",
        {},
        _refresh_sidebar_status(resolved_dir),
    )


def _on_upload_external_image(
    uploaded_path: str | None,
    active_dir: str,
    auto_mode: bool = True,
) -> tuple[Any, str, str, str, dict[str, float], str]:
    """Register optional external image upload in shared backend state and auto-classify in automatic mode."""
    resolved_dir = active_dir or get_shared_image_reference().get("dataset_dir") or get_default_dataset_source()
    if not uploaded_path:
        _set_workflow_stages(classification="Waiting")
        return (
            gr.update(value=None),
            "",
            build_status_banner("Select a dataset image or optionally upload an external JPG, JPEG, or PNG image.", variant="neutral"),
            "",
            {},
            _refresh_sidebar_status(resolved_dir),
        )

    try:
        persisted_path = str(_persist_uploaded_image(uploaded_path))
    except Exception as exc:
        _set_workflow_stages(classification="Failed")
        return (
            gr.update(value=None),
            "",
            build_status_banner(f"Uploaded image could not be read: {exc}. Please re-upload the image.", variant="error"),
            "",
            {},
            _refresh_sidebar_status(resolved_dir),
        )

    set_shared_image_reference(image_path=persisted_path, dataset_dir=resolved_dir)
    if auto_mode:
        _, name_html, status_html, pred_html, probs, sb = _classify_image_action(persisted_path, resolved_dir)
        return gr.update(value=None), name_html, status_html, pred_html, probs, sb

    image_name_html = _build_image_name_html(persisted_path, None)
    return (
        gr.update(value=None),
        image_name_html,
        build_status_banner(f"Uploaded {Path(persisted_path).name}. Click Predict to classify.", variant="neutral"),
        "",
        {},
        _refresh_sidebar_status(resolved_dir),
    )


def _switch_section(target: str) -> tuple[Any, ...]:
    """Toggle visibility across the five functional sections and highlight the active nav button."""
    section_keys = ["dataset", "preprocessing", "training", "evaluation", "classify"]
    vis_updates = [gr.update(visible=(key == target)) for key in section_keys]
    btn_updates = [
        gr.update(variant="primary" if key == target else "secondary")
        for key in section_keys
    ]
    return tuple(vis_updates + btn_updates)


def create_dashboard() -> gr.Blocks:
    """Assemble and return the full WasteWise AI Gradio application."""
    default_dataset_source = get_default_dataset_source()
    init_preload = preload_saved_model(BEST_MODEL_PATH)
    _init_workflow_stages(default_dataset_source)
    init_sidebar_status = _refresh_sidebar_status(default_dataset_source)
    init_ds_banner, init_ds_cards, init_ds_df, init_ds_plot, init_ds_gallery = _load_dataset_section(default_dataset_source)
    init_tr_banner, init_tr_cards, init_tr_df, init_tr_plot1, init_tr_plot2 = _initial_training_state()
    init_ev_banner, init_ev_cards, init_ev_cm, init_ev_report = _initial_evaluation_state()
    init_cls_ds_banner, init_cls_ds_choices, _ = _get_dataset_image_choices(default_dataset_source, "All Categories")
    set_shared_image_reference(dataset_dir=default_dataset_source)
    init_cls_status_banner = (
        build_status_banner(
            f"{_clean_ui_status_text(init_preload['status_text'])} — select a dataset image above or optionally upload an external image, then click Predict.",
            variant="success",
        )
        if init_preload["loaded"]
        else build_status_banner(
            f"{_clean_ui_status_text(init_preload['status_text'])}. Train the model in Model Training before classifying.",
            variant="neutral",
        )
    )

    with gr.Blocks(title="WasteWise AI – Intelligent Waste Classification Using Deep Learning") as demo:
        active_dataset_dir_state = gr.State(value=default_dataset_source)
        gr.HTML(build_header_html())

        with gr.Row():
            # Sidebar Navigation
            with gr.Column(scale=1, min_width=230, elem_classes=["sidebar-panel"]):
                gr.HTML('<div class="sidebar-title">Navigation</div>')
                nav_dataset = gr.Button("🗂️  Dataset Management", variant="primary", elem_classes=["nav-btn"])
                nav_preproc = gr.Button("🖼️  Image Preprocessing", variant="secondary", elem_classes=["nav-btn"])
                nav_training = gr.Button("⚙️  Model Training", variant="secondary", elem_classes=["nav-btn"])
                nav_eval = gr.Button("📈  Model Evaluation", variant="secondary", elem_classes=["nav-btn"])
                nav_classify = gr.Button("♻️  Waste Classification", variant="secondary", elem_classes=["nav-btn"])
                auto_mode_checkbox = gr.Checkbox(
                    value=True,
                    label="Automatic Workflow Mode",
                    info="Auto-run next stage on completion (manual buttons stay active)",
                )
                sidebar_status_html = gr.HTML(init_sidebar_status)

            # Main Content Area
            with gr.Column(scale=4, elem_classes=["content-panel"]):
                # SECTION 1: DATASET MANAGEMENT
                with gr.Column(visible=True) as sec_dataset:
                    gr.HTML(
                        build_section_heading(
                            "Dataset Management",
                            "Inspect local TrashNet category folders, split counts, class distribution, and real sample images.",
                        )
                    )
                    with gr.Row():
                        dataset_dir_input = gr.Textbox(
                            value=default_dataset_source,
                            label="Dataset Directory Path",
                            scale=4,
                        )
                        load_dataset_btn = gr.Button("Load & Inspect Dataset", variant="primary", scale=1)

                    ds_status_html = gr.HTML(init_ds_banner)
                    ds_cards_html = gr.HTML(init_ds_cards)
                    with gr.Row():
                        ds_counts_df = gr.Dataframe(
                            value=init_ds_df,
                            label="Category Breakdown",
                            interactive=False,
                            scale=1,
                        )
                        ds_dist_plot = gr.Plot(
                            value=init_ds_plot,
                            label="Category Distribution Chart",
                            scale=2,
                        )
                    ds_sample_gallery = gr.Gallery(
                        value=init_ds_gallery,
                        label="Sample Images (One Per Category)",
                        columns=3,
                        rows=2,
                        height="auto",
                        object_fit="cover",
                    )

                # SECTION 2: IMAGE PREPROCESSING
                with gr.Column(visible=False) as sec_preprocessing:
                    gr.HTML(
                        build_section_heading(
                            "Image Preprocessing",
                            "Automated image loading, RGB conversion, resizing (224x224), and pixel normalization.",
                        )
                    )
                    prep_ds_image = gr.Dropdown(
                        choices=init_cls_ds_choices,
                        value=None,
                        label="Select Image from Loaded Dataset (Automatically Caches Preprocessed Result)",
                        filterable=True,
                        num_choices_shown=250,
                    )
                    with gr.Row():
                        prep_input_img = _attach_safe_image_preprocess(
                            gr.Image(
                                type="filepath",
                                sources=["upload"],
                                label="Input Image (JPG, JPEG, PNG)",
                                height=280,
                            )
                        )
                        with gr.Column():
                            prep_orig_preview = gr.Image(
                                type="numpy",
                                label="Original Image (RGB)",
                                interactive=False,
                                height=260,
                            )
                        with gr.Column():
                            prep_proc_preview = gr.Image(
                                type="numpy",
                                label="Preprocessed Image (224x224 Normalized Preview)",
                                interactive=False,
                                height=260,
                            )

                    with gr.Row():
                        run_prep_btn = gr.Button("Run Preprocessing Pipeline", variant="primary")
                        load_sample_prep_btn = gr.Button("Load Sample Image from Dataset", variant="secondary")

                    prep_status_html = gr.HTML(
                        build_status_banner("Upload an image or load a dataset sample to inspect preprocessing.", variant="neutral")
                    )
                    prep_cards_html = gr.HTML("")

                # SECTION 4: MODEL TRAINING
                with gr.Column(visible=False) as sec_training:
                    gr.HTML(
                        build_section_heading(
                            "Model Training",
                            "Deep learning model training and validation across six waste categories.",
                        )
                    )
                    with gr.Row():
                        train_epochs_input = gr.Slider(
                            minimum=1,
                            maximum=20,
                            value=DEFAULT_EPOCHS,
                            step=1,
                            label="Epochs",
                        )
                        train_batch_input = gr.Dropdown(
                            choices=[4, 8, 16, 32],
                            value=DEFAULT_BATCH_SIZE,
                            label="Batch Size",
                        )
                        train_lr_input = gr.Number(
                            value=DEFAULT_LEARNING_RATE,
                            label="Learning Rate",
                            precision=5,
                        )
                    train_resume_checkbox = gr.Checkbox(
                        value=False,
                        label="Resume from saved checkpoint (continue remaining epochs without restarting)",
                    )
                    start_train_btn = gr.Button("Start Training", variant="primary")

                    train_status_html = gr.HTML(init_tr_banner)
                    train_cards_html = gr.HTML(init_tr_cards)
                    train_history_df = gr.Dataframe(
                        value=init_tr_df,
                        label="Epoch Metrics (Actual Training & Validation Results)",
                        interactive=False,
                    )
                    with gr.Row():
                        train_loss_img = gr.Image(
                            value=init_tr_plot1,
                            label="Training Loss & Accuracy",
                            interactive=False,
                        )
                        val_loss_img = gr.Image(
                            value=init_tr_plot2,
                            label="Validation Loss & Accuracy",
                            interactive=False,
                        )

                # SECTION 5: MODEL EVALUATION
                with gr.Column(visible=False) as sec_evaluation:
                    gr.HTML(
                        build_section_heading(
                            "Model Evaluation",
                            "Evaluate the saved model strictly on the held-out test dataset to measure generalization.",
                        )
                    )
                    run_eval_btn = gr.Button("Run Test Evaluation", variant="primary")
                    eval_status_html = gr.HTML(init_ev_banner)
                    eval_cards_html = gr.HTML(init_ev_cards)

                    with gr.Row():
                        eval_cm_img = gr.Image(
                            value=init_ev_cm,
                            label="Confusion Matrix Heatmap (6 Waste Categories)",
                            interactive=False,
                            scale=1,
                        )
                        with gr.Column(scale=1):
                            eval_report_box = gr.HTML(
                                value=init_ev_report,
                            )

                # SECTION 5: WASTE IMAGE CLASSIFICATION (GRADIO DEMONSTRATION)
                with gr.Column(visible=False) as sec_classify:
                    gr.HTML(
                        build_section_heading(
                            "Waste Image Classification",
                            "Select an image from the dataset loaded in Dataset Management or upload an external JPG, JPEG, or PNG image.",
                        )
                    )
                    classify_ds_info_html = gr.HTML(init_cls_ds_banner)
                    with gr.Row():
                        classify_ds_category = gr.Dropdown(
                            choices=["All Categories"] + DISPLAY_CLASS_LIST,
                            value="All Categories",
                            label="Filter by Dataset Category",
                            scale=1,
                        )
                        classify_ds_image = gr.Dropdown(
                            choices=init_cls_ds_choices,
                            value=None,
                            label="Select Dataset Image (Browse or Type Filename)",
                            filterable=True,
                            num_choices_shown=250,
                            scale=2,
                        )
                        use_preprocessed_btn = gr.Button(
                            "Use Last Preprocessed Image",
                            variant="secondary",
                            scale=1,
                        )

                    with gr.Row():
                        with gr.Column(scale=1):
                            classify_input_img = _attach_safe_image_preprocess(
                                gr.Image(
                                    type="filepath",
                                    sources=["upload"],
                                    label="Predicted Image Preview / Optional Upload (JPG, JPEG, PNG)",
                                    height=320,
                                )
                            )
                            classify_image_name_html = gr.HTML("")
                            classify_btn = gr.Button("Predict", variant="primary")

                        with gr.Column(scale=1):
                            classify_status_html = gr.HTML(init_cls_status_banner)
                            classify_pred_html = gr.HTML("")
                            classify_probs_label = gr.Label(
                                num_top_classes=6,
                                label="Category Probability Scores",
                            )

        # Navigation wiring
        sections_and_btns = [
            sec_dataset,
            sec_preprocessing,
            sec_training,
            sec_evaluation,
            sec_classify,
            nav_dataset,
            nav_preproc,
            nav_training,
            nav_eval,
            nav_classify,
        ]
        nav_dataset.click(fn=lambda: _switch_section("dataset"), outputs=sections_and_btns, show_progress="hidden")
        nav_preproc.click(fn=lambda: _switch_section("preprocessing"), outputs=sections_and_btns, show_progress="hidden")
        nav_training.click(fn=lambda: _switch_section("training"), outputs=sections_and_btns, show_progress="hidden")
        nav_eval.click(fn=lambda: _switch_section("evaluation"), outputs=sections_and_btns, show_progress="hidden")
        nav_classify.click(fn=lambda: _switch_section("classify"), outputs=sections_and_btns, show_progress="hidden")

        # Section actions
        load_dataset_btn.click(
            fn=_load_dataset_and_sync,
            inputs=[dataset_dir_input, auto_mode_checkbox, train_epochs_input, train_batch_input, train_lr_input],
            outputs=[
                ds_status_html,
                ds_cards_html,
                ds_counts_df,
                ds_dist_plot,
                ds_sample_gallery,
                active_dataset_dir_state,
                classify_ds_info_html,
                classify_ds_category,
                classify_ds_image,
                prep_ds_image,
                prep_input_img,
                prep_orig_preview,
                prep_proc_preview,
                prep_cards_html,
                prep_status_html,
                train_status_html,
                train_cards_html,
                train_history_df,
                train_loss_img,
                val_loss_img,
                eval_status_html,
                eval_cards_html,
                eval_cm_img,
                eval_report_box,
                classify_input_img,
                classify_image_name_html,
                sidebar_status_html,
            ],
            concurrency_limit=1,
            show_progress="minimal",
            show_progress_on=[ds_status_html],
        )

        prep_ds_image.change(
            fn=_on_select_prep_dataset_image,
            inputs=[prep_ds_image],
            outputs=[prep_input_img, prep_orig_preview, prep_proc_preview, prep_cards_html, prep_status_html, sidebar_status_html],
            show_progress="minimal",
            show_progress_on=[prep_status_html],
        )
        run_prep_btn.click(
            fn=_run_preprocessing_with_status,
            inputs=[prep_input_img],
            outputs=[prep_orig_preview, prep_proc_preview, prep_cards_html, prep_status_html, sidebar_status_html],
            show_progress="minimal",
            show_progress_on=[prep_status_html],
        )
        load_sample_prep_btn.click(
            fn=_load_sample_for_preprocessing,
            outputs=[prep_input_img, prep_orig_preview, prep_proc_preview, prep_cards_html, prep_status_html, sidebar_status_html],
            show_progress="minimal",
            show_progress_on=[prep_status_html],
        )

        start_train_btn.click(
            fn=_run_training_stream,
            inputs=[train_epochs_input, train_batch_input, train_lr_input, train_resume_checkbox, auto_mode_checkbox],
            outputs=[
                train_status_html,
                train_cards_html,
                train_history_df,
                train_loss_img,
                val_loss_img,
                eval_status_html,
                eval_cards_html,
                eval_cm_img,
                eval_report_box,
                sidebar_status_html,
            ],
            concurrency_limit=1,
            show_progress="minimal",
            show_progress_on=[train_status_html],
        )

        run_eval_btn.click(
            fn=_run_evaluation_action,
            outputs=[
                eval_status_html,
                eval_cards_html,
                eval_cm_img,
                eval_report_box,
                sidebar_status_html,
            ],
            concurrency_limit=1,
            show_progress="minimal",
            show_progress_on=[eval_status_html],
        )

        classify_ds_category.change(
            fn=_filter_dataset_images,
            inputs=[classify_ds_category, active_dataset_dir_state],
            outputs=[classify_ds_info_html, classify_ds_image],
            show_progress="hidden",
        )

        classify_ds_image.change(
            fn=_on_select_dataset_image,
            inputs=[classify_ds_image, active_dataset_dir_state, auto_mode_checkbox],
            outputs=[
                classify_input_img,
                classify_image_name_html,
                classify_status_html,
                classify_pred_html,
                classify_probs_label,
                sidebar_status_html,
            ],
            show_progress="minimal",
            show_progress_on=[classify_status_html],
        )

        classify_input_img.upload(
            fn=_on_upload_external_image,
            inputs=[classify_input_img, active_dataset_dir_state, auto_mode_checkbox],
            outputs=[
                classify_ds_image,
                classify_image_name_html,
                classify_status_html,
                classify_pred_html,
                classify_probs_label,
                sidebar_status_html,
            ],
            show_progress="minimal",
            show_progress_on=[classify_status_html],
        )

        use_preprocessed_btn.click(
            fn=_use_last_preprocessed_image,
            inputs=[active_dataset_dir_state, auto_mode_checkbox],
            outputs=[
                classify_ds_image,
                classify_input_img,
                classify_image_name_html,
                classify_status_html,
                classify_pred_html,
                classify_probs_label,
                sidebar_status_html,
            ],
            show_progress="minimal",
            show_progress_on=[classify_status_html],
        )

        classify_btn.click(
            fn=_classify_image_action,
            inputs=[classify_input_img, active_dataset_dir_state],
            outputs=[
                classify_input_img,
                classify_image_name_html,
                classify_status_html,
                classify_pred_html,
                classify_probs_label,
                sidebar_status_html,
            ],
            show_progress="minimal",
            show_progress_on=[classify_status_html],
        )

    return demo
