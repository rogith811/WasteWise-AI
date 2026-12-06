"""Reusable HTML status cards, CSS styling, and Gradio UI helper functions."""

from __future__ import annotations

import html
import re
from typing import Any

CUSTOM_CSS = """
/* Midnight Black (#0B0F0E) + Deep Charcoal (#171D1A) + Pure White (#FFFFFF) + Lime Green (#A3E635) */
:root {
    --midnight: #0B0F0E;
    --charcoal: #171D1A;
    --charcoal-hover: #212A25;
    --pure-white: #FFFFFF;
    --lime: #A3E635;
    --soft-lime: #BEF264;
    --light-grey: #E5E7EB;
    --muted-grey: #9CA3AF;
    --dark-border: #27312C;
}

body, .gradio-container {
    background-color: #0B0F0E !important;
    color: #FFFFFF !important;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
    max-width: 1380px !important;
    margin: 0 auto !important;
    padding: 18px 20px 30px 20px !important;
}

/* Header Banner */
.app-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
    background-color: #171D1A;
    color: #FFFFFF;
    padding: 20px 26px;
    border-radius: 16px;
    margin-bottom: 18px;
    border: 1px solid #27312C;
    border-left: 4px solid #A3E635;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}

.header-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}

.header-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background-color: #0B0F0E;
    border: 1px solid #A3E635;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.app-header h1 {
    margin: 0;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #FFFFFF !important;
}

.app-header p {
    margin: 4px 0 0 0;
    font-size: 0.92rem;
    color: #9CA3AF !important;
}

.header-pill {
    background-color: #0B0F0E;
    border: 1px solid #2E3A34;
    color: #A3E635;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    white-space: nowrap;
}

/* Sidebar Navigation */
.sidebar-panel {
    background-color: #0B0F0E !important;
    border: 1px solid #27312C !important;
    border-radius: 16px !important;
    padding: 18px 14px !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.32) !important;
    align-self: flex-start;
}

.sidebar-title {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #9CA3AF;
    margin: 2px 0 12px 6px;
    padding-bottom: 8px;
    border-bottom: 1px solid #27312C;
}

.nav-btn {
    margin-bottom: 6px !important;
}

.nav-btn button {
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 11px !important;
    padding: 11px 14px !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease, transform 0.1s ease !important;
}

.nav-btn button.primary {
    background-color: #A3E635 !important;
    border-color: #A3E635 !important;
    color: #0B0F0E !important;
    box-shadow: 0 3px 12px rgba(163, 230, 53, 0.22) !important;
}

.nav-btn button.primary:hover {
    background-color: #BEF264 !important;
    border-color: #BEF264 !important;
    color: #0B0F0E !important;
}

.nav-btn button.secondary {
    background-color: #171D1A !important;
    border: 1px solid #27312C !important;
    color: #FFFFFF !important;
}

.nav-btn button.secondary:hover {
    background-color: #212A25 !important;
    border-color: #BEF264 !important;
    color: #BEF264 !important;
}

/* Main Content Area */
.content-panel {
    background-color: #171D1A !important;
    border: 1px solid #27312C !important;
    border-radius: 16px !important;
    padding: 24px 26px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3) !important;
}

.section-heading {
    display: flex;
    flex-direction: column;
    gap: 4px;
    border-bottom: 1px solid #27312C;
    padding-bottom: 12px;
    margin-bottom: 18px;
}

.section-heading h2 {
    margin: 0;
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #FFFFFF !important;
}

.section-heading p {
    margin: 0;
    font-size: 0.92rem;
    color: #9CA3AF !important;
}

/* KPI Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
    margin: 12px 0 18px 0;
}

.kpi-card {
    background-color: #0B0F0E;
    border: 1px solid #27312C;
    border-left: 4px solid #A3E635;
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.24);
    transition: border-color 0.16s ease;
}

.kpi-card:hover {
    border-color: #BEF264;
}

.kpi-card.warn {
    background-color: #171D1A;
    border-color: #5C4417;
    border-left-color: #FBBF24;
}

.kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #9CA3AF;
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 1.24rem;
    font-weight: 700;
    color: #A3E635;
    line-height: 1.28;
    font-variant-numeric: tabular-nums;
}

.kpi-card.warn .kpi-value {
    color: #FBBF24;
}

.kpi-sub {
    font-size: 0.81rem;
    color: #9CA3AF;
    margin-top: 5px;
}

/* Status Banners */
.status-banner {
    display: flex;
    align-items: center;
    gap: 10px;
    background-color: #0B0F0E;
    border: 1px solid #2E4224;
    border-left: 4px solid #A3E635;
    border-radius: 10px;
    padding: 12px 16px;
    color: #FFFFFF;
    font-size: 0.92rem;
    font-weight: 500;
    margin: 10px 0 14px 0;
}

.status-banner .status-icon {
    color: #A3E635;
}

.status-banner.error {
    background-color: #1C1213;
    border-color: #5B2323;
    border-left-color: #F87171;
    color: #FFFFFF;
}

.status-banner.error .status-icon {
    color: #F87171;
}

.status-banner.neutral {
    background-color: #0B0F0E;
    border-color: #27312C;
    border-left-color: #9CA3AF;
    color: #E5E7EB;
}

.status-banner.neutral .status-icon {
    color: #9CA3AF;
}

.status-icon {
    flex-shrink: 0;
    display: inline-flex;
    align-items: center;
}

/* Prediction Card */
.prediction-box {
    background-color: #0B0F0E;
    border: 1px solid #A3E635;
    border-left: 5px solid #A3E635;
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 4px 16px rgba(163, 230, 53, 0.1);
}

.prediction-box .pred-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #9CA3AF;
}

.prediction-box .pred-class {
    font-size: 1.9rem;
    font-weight: 800;
    color: #A3E635;
    margin-top: 4px;
    letter-spacing: -0.01em;
}

.prediction-box .pred-conf {
    display: inline-block;
    margin-top: 8px;
    padding: 4px 12px;
    border-radius: 999px;
    background-color: #171D1A;
    border: 1px solid #2E3A34;
    font-size: 0.86rem;
    font-weight: 600;
    color: #FFFFFF;
    font-variant-numeric: tabular-nums;
}

.prediction-meta {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px dashed #27312C;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 8px 14px;
    font-size: 0.86rem;
    color: #FFFFFF;
}

.prediction-meta-item strong {
    display: block;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #9CA3AF;
    margin-bottom: 2px;
}

.match-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    margin-top: 10px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
}

.match-badge.match {
    background-color: #A3E635;
    color: #0B0F0E;
}

.match-badge.mismatch {
    background-color: #2A1617;
    border: 1px solid #F87171;
    color: #FECACA;
}

.match-badge.external {
    background-color: #171D1A;
    border: 1px solid #2E3A34;
    color: #E5E7EB;
}

/* Sidebar System Readiness Box */
.sidebar-status {
    margin-top: 14px;
    padding: 13px 14px;
    background-color: #171D1A;
    border: 1px solid #27312C;
    border-radius: 12px;
    font-size: 0.82rem;
    color: #E5E7EB;
}

.sidebar-status-title {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #A3E635;
    margin-bottom: 8px;
}

.readiness-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 5px 0;
    border-bottom: 1px dashed #27312C;
    color: #9CA3AF;
}

.readiness-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.readiness-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-weight: 600;
    color: #FFFFFF;
}

.dot-ready {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #A3E635;
    display: inline-block;
}

.dot-processing {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #BEF264;
    display: inline-block;
}

.dot-pending {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #9CA3AF;
    display: inline-block;
}

.dot-failed {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #F87171;
    display: inline-block;
}

/* Gradio Controls, Inputs, Buttons, Tables & Chart Surfaces */
.content-panel .block {
    background-color: #0B0F0E !important;
    border-radius: 12px !important;
    border: 1px solid #27312C !important;
}

.content-panel label,
.content-panel .label-wrap,
.content-panel span[data-testid="block-info"] {
    color: #FFFFFF !important;
}

.content-panel input,
.content-panel textarea,
.content-panel select {
    background-color: #171D1A !important;
    color: #FFFFFF !important;
    border-color: #2E3A34 !important;
}

.content-panel input:focus,
.content-panel textarea:focus {
    border-color: #A3E635 !important;
}

/* Pure White chart/plot surfaces for crisp contrast on Matplotlib figures */
.content-panel .plot-container,
.content-panel [data-testid="plot"] {
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
    padding: 6px !important;
}

/* Image Upload & Preview Area */
.content-panel [data-testid="image"] {
    background-color: #0B0F0E !important;
    color: #FFFFFF !important;
}

.content-panel [data-testid="image"] .upload-container,
.content-panel .wrap {
    color: #E5E7EB !important;
}

/* Label Component (Category Probability Scores) */
.content-panel .output-class,
.content-panel [data-testid="label"] {
    background-color: #0B0F0E !important;
    color: #FFFFFF !important;
}

.content-panel [data-testid="label"] .bar,
.content-panel .confidence-bar {
    background-color: #A3E635 !important;
}

/* Dataframe Tables */
.content-panel table {
    color: #FFFFFF !important;
    background-color: #171D1A !important;
}

.content-panel table thead th {
    background-color: #0B0F0E !important;
    color: #A3E635 !important;
    font-weight: 700 !important;
    border-bottom: 1px solid #27312C !important;
}

.content-panel table tbody td {
    color: #FFFFFF !important;
    border-bottom: 1px solid #222B26 !important;
}

/* Buttons & Interactions */
button.primary {
    background-color: #A3E635 !important;
    border-color: #A3E635 !important;
    color: #0B0F0E !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    transition: background-color 0.15s ease, transform 0.1s ease, box-shadow 0.15s ease !important;
}

button.primary:hover:not(:disabled) {
    background-color: #BEF264 !important;
    border-color: #BEF264 !important;
    color: #0B0F0E !important;
    box-shadow: 0 4px 14px rgba(163, 230, 53, 0.25) !important;
}

button.secondary {
    background-color: #171D1A !important;
    border: 1px solid #2E3A34 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease, transform 0.1s ease !important;
}

button.secondary:hover:not(:disabled) {
    background-color: #212A25 !important;
    border-color: #BEF264 !important;
    color: #BEF264 !important;
}

button:active:not(:disabled) {
    transform: scale(0.985) !important;
}

button:disabled {
    opacity: 0.45 !important;
    cursor: not-allowed !important;
    background-color: #1A201D !important;
    border-color: #27312C !important;
    color: #9CA3AF !important;
}

/* Structured Classification Report Table (Pure White card surface for maximum clarity) */
.report-card {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
}

.report-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 11px 16px;
    background-color: #0B0F0E;
    border-bottom: 2px solid #A3E635;
}

.report-card-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: #FFFFFF;
}

.report-card-sub {
    font-size: 0.76rem;
    font-weight: 600;
    color: #A3E635;
}

.report-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    font-variant-numeric: tabular-nums;
    background-color: #FFFFFF;
}

.report-table thead th {
    background-color: #F3F4F6;
    color: #0B0F0E;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 10px 14px;
    border-bottom: 1px solid #E5E7EB;
    text-align: right;
}

.report-table thead th:first-child {
    text-align: left;
}

.report-table tbody td {
    padding: 10px 14px;
    border-bottom: 1px solid #E5E7EB;
    color: #0B0F0E;
    text-align: right;
}

.report-table tbody td:first-child {
    text-align: left;
    font-weight: 700;
    color: #0B0F0E;
}

.report-table tbody tr:nth-child(even) {
    background-color: #F9FAFB;
}

.report-table tbody tr.summary-row {
    background-color: #F3F4F6;
    font-weight: 700;
}

.report-table tbody tr.summary-divider td {
    border-top: 2px solid #0B0F0E;
}

.f1-cell {
    display: inline-flex;
    align-items: center;
    justify-content: flex-end;
    gap: 8px;
}

.f1-bar-bg {
    width: 52px;
    height: 7px;
    background-color: #E5E7EB;
    border-radius: 999px;
    overflow: hidden;
}

.f1-bar-fill {
    height: 100%;
    background-color: #A3E635;
    border: 1px solid #4D7C0F;
    border-radius: 999px;
}
"""


def build_header_html() -> str:
    """Return the top application header HTML."""
    return """
    <div class="app-header">
        <div class="header-brand">
            <div class="header-icon" aria-hidden="true">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#A3E635" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M7 19H4.815a1.83 1.83 0 0 1-1.57-.881 1.785 1.785 0 0 1-.004-1.784L7.196 9.5"/>
                    <path d="M11 19h8.203a1.83 1.83 0 0 0 1.556-.89 1.784 1.784 0 0 0 0-1.775l-1.226-2.12"/>
                    <path d="m14 16-3 3 3 3"/>
                    <path d="M8.293 13.596 7.196 9.5 3.1 10.598"/>
                    <path d="m9.344 5.811 1.093-1.892A1.83 1.83 0 0 1 11.985 3a1.784 1.784 0 0 1 1.546.888l3.943 6.843"/>
                    <path d="m13.378 9.633 4.096 1.098 1.097-4.096"/>
                </svg>
            </div>
            <div>
                <h1>WasteWise AI</h1>
                <p>AI-powered visual recognition for intelligent waste classification.</p>
            </div>
        </div>
    </div>
    """


def build_section_heading(title: str, subtitle: str) -> str:
    """Return consistent section heading markup."""
    return (
        f'<div class="section-heading">'
        f"<h2>{html.escape(title)}</h2>"
        f"<p>{html.escape(subtitle)}</p>"
        f"</div>"
    )


def build_status_banner(message: str, variant: str = "success") -> str:
    """Return a clean status banner (success | error | neutral)."""
    cls = "status-banner"
    if variant == "error":
        cls += " error"
        icon = (
            '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
            '<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
        )
    elif variant == "neutral":
        cls += " neutral"
        icon = (
            '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
            '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
        )
    else:
        icon = (
            '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
        )
    return f'<div class="{cls}"><span class="status-icon">{icon}</span><span>{html.escape(message)}</span></div>'


def build_kpi_cards_html(cards: list[dict[str, str]]) -> str:
    """Render responsive metric/status cards."""
    parts = ['<div class="kpi-grid">']
    for card in cards:
        warn_cls = " warn" if card.get("warn") else ""
        label = html.escape(card.get("label", ""))
        value = html.escape(card.get("value", ""))
        sub = html.escape(card.get("sub", ""))
        sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
        parts.append(
            f'<div class="kpi-card{warn_cls}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f"{sub_html}"
            f"</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def build_sidebar_status_html(
    dataset_info: dict[str, Any],
    training_status: dict[str, Any],
    eval_status: dict[str, Any],
    workflow_stages: dict[str, str] | None = None,
) -> str:
    """Build sidebar system readiness and five-stage workflow status HTML."""
    dataset_loaded = bool(dataset_info.get("loaded"))
    total_images = int(dataset_info.get("total_images", 0))
    trained = bool(training_status.get("trained"))
    evaluated = bool(eval_status.get("evaluated"))

    ds_dot = "dot-ready" if dataset_loaded else "dot-pending"
    tr_dot = "dot-ready" if trained else "dot-pending"
    ev_dot = "dot-ready" if evaluated else "dot-pending"

    ds_text = f"Loaded ({total_images:,})" if dataset_loaded else "Not loaded"
    tr_text = "Model Loaded" if trained else "Not trained"
    ev_text = "Done" if evaluated else "Pending"

    stage_labels = [
        ("dataset", "1. Dataset"),
        ("preprocessing", "2. Preprocessing"),
        ("training", "3. Training"),
        ("evaluation", "4. Evaluation"),
        ("classification", "5. Classification"),
    ]
    stages = workflow_stages or {
        "dataset": "Completed" if dataset_loaded else "Waiting",
        "preprocessing": "Waiting",
        "training": "Completed" if trained else "Waiting",
        "evaluation": "Completed" if evaluated else "Waiting",
        "classification": "Waiting",
    }

    dot_for_status = {
        "Completed": "dot-ready",
        "Processing": "dot-processing",
        "Waiting": "dot-pending",
        "Failed": "dot-failed",
    }
    stage_rows = []
    for key, label in stage_labels:
        state = stages.get(key, "Waiting")
        dot_cls = dot_for_status.get(state, "dot-pending")
        stage_rows.append(
            f'<div class="readiness-row"><span>{html.escape(label)}</span>'
            f'<span class="readiness-pill"><span class="{dot_cls}"></span>{html.escape(state)}</span></div>'
        )

    return (
        '<div class="sidebar-status">'
        '<div class="sidebar-status-title">System Readiness</div>'
        f'<div class="readiness-row"><span>Dataset</span><span class="readiness-pill"><span class="{ds_dot}"></span>{html.escape(ds_text)}</span></div>'
        f'<div class="readiness-row"><span>Model</span><span class="readiness-pill"><span class="{tr_dot}"></span>{html.escape(tr_text)}</span></div>'
        f'<div class="readiness-row"><span>Evaluation</span><span class="readiness-pill"><span class="{ev_dot}"></span>{html.escape(ev_text)}</span></div>'
        '<div class="sidebar-status-title" style="margin-top:12px;">Workflow Status</div>'
        f"{''.join(stage_rows)}"
        "</div>"
    )


def build_prediction_card_html(
    predicted_category: str,
    confidence: float,
    architecture: str,
    filename: str | None = None,
    actual_label: str | None = None,
    preprocessing_note: str | None = None,
) -> str:
    """Render the main prediction result card for Waste Image Classification."""
    meta_parts: list[str] = []
    if filename:
        meta_parts.append(
            f'<div class="prediction-meta-item"><strong>Original Filename</strong>{html.escape(filename)}</div>'
        )
    if actual_label is not None:
        meta_parts.append(
            f'<div class="prediction-meta-item"><strong>Actual Category</strong>{html.escape(actual_label)}</div>'
        )
        is_match = predicted_category.strip().lower() == actual_label.strip().lower()
        badge_cls = "match" if is_match else "mismatch"
        badge_text = (
            "Correct: Predicted category matches actual dataset label"
            if is_match
            else f"Incorrect: Predicted {predicted_category}, Actual {actual_label}"
        )
        badge_html = f'<div class="match-badge {badge_cls}">{html.escape(badge_text)}</div>'
    else:
        meta_parts.append(
            '<div class="prediction-meta-item"><strong>Source</strong>Optional External Upload</div>'
        )
        badge_html = '<div class="match-badge external">External Upload (no dataset ground truth)</div>'

    if preprocessing_note:
        meta_parts.append(
            f'<div class="prediction-meta-item"><strong>Preprocessing</strong>{html.escape(preprocessing_note)}</div>'
        )

    meta_html = f'<div class="prediction-meta">{"".join(meta_parts)}</div>' if meta_parts else ""
    return (
        '<div class="prediction-box">'
        '<div class="pred-label">Predicted Waste Category</div>'
        f'<div class="pred-class">{html.escape(predicted_category)}</div>'
        f'<div class="pred-conf">Confidence: {confidence * 100:.2f}%</div>'
        f"{badge_html}"
        f"{meta_html}"
        "</div>"
    )


def build_classification_report_html(report_text: str) -> str:
    """Format sklearn classification_report text into a structured HTML table."""
    text = (report_text or "").strip()
    if not text or text.startswith("No classification report") or text.startswith("Evaluation failed"):
        variant = "error" if text.startswith("Evaluation failed") else "neutral"
        return build_status_banner(text or "No classification report generated yet.", variant=variant)

    class_rows: list[tuple[str, str, str, str, float, str]] = []
    summary_rows: list[tuple[str, str, str, str, float, str]] = []

    row_pattern = re.compile(
        r"^(?P<label>.+?)\s+(?P<p>\d+\.\d+)\s+(?P<r>\d+\.\d+)\s+(?P<f1>\d+\.\d+)\s+(?P<sup_>\d+)\s*$"
    )
    acc_pattern = re.compile(
        r"^accuracy\s+(?P<acc>\d+\.\d+)\s+(?P<sup_>\d+)\s*$"
    )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("precision"):
            continue
        acc_match = acc_pattern.match(line)
        if acc_match:
            acc_val = float(acc_match.group("acc"))
            sup_val = acc_match.group("sup_")
            summary_rows.append(("Accuracy", "—", "—", f"{acc_val * 100:.2f}%", acc_val * 100.0, sup_val))
            continue

        row_match = row_pattern.match(line)
        if row_match:
            label = row_match.group("label").strip()
            p_val = float(row_match.group("p")) * 100.0
            r_val = float(row_match.group("r")) * 100.0
            f1_val = float(row_match.group("f1")) * 100.0
            sup_val = row_match.group("sup_")
            entry = (
                label.title() if label in ("macro avg", "weighted avg") else label,
                f"{p_val:.2f}%",
                f"{r_val:.2f}%",
                f"{f1_val:.2f}%",
                f1_val,
                sup_val,
            )
            if label.lower() in ("macro avg", "weighted avg"):
                summary_rows.append(entry)
            else:
                class_rows.append(entry)

    if not class_rows and not summary_rows:
        return f'<div class="report-card"><pre style="padding:14px;margin:0;color:#0B0F0E;">{html.escape(text)}</pre></div>'

    def _render_row(row: tuple[str, str, str, str, float, str], cls_name: str = "") -> str:
        label, prec, rec, f1_str, f1_num, sup = row
        bar_w = max(0.0, min(100.0, f1_num))
        tr_attr = f' class="{cls_name}"' if cls_name else ""
        return (
            f"<tr{tr_attr}>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{html.escape(prec)}</td>"
            f"<td>{html.escape(rec)}</td>"
            f'<td><div class="f1-cell"><span>{html.escape(f1_str)}</span>'
            f'<div class="f1-bar-bg"><div class="f1-bar-fill" style="width:{bar_w:.1f}%;"></div></div></div></td>'
            f"<td>{html.escape(sup)}</td>"
            "</tr>"
        )

    body_html = [_render_row(r) for r in class_rows]
    for idx, r in enumerate(summary_rows):
        row_cls = "summary-row summary-divider" if idx == 0 else "summary-row"
        body_html.append(_render_row(r, cls_name=row_cls))

    return (
        '<div class="report-card">'
        '<div class="report-card-header">'
        '<span class="report-card-title">Classification Report</span>'
        '<span class="report-card-sub">Per-Class &amp; Aggregate Test Metrics</span>'
        "</div>"
        '<table class="report-table">'
        "<thead><tr>"
        "<th>Category</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th>"
        "</tr></thead>"
        f"<tbody>{''.join(body_html)}</tbody>"
        "</table>"
        "</div>"
    )
