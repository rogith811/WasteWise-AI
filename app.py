"""Application entry point launching the Visual Waste Category Recognition Gradio dashboard."""

from __future__ import annotations

import os
import utils.config  # noqa: F401 - initializes cache & environment paths first (including GRADIO_TEMP_DIR)
import gradio as gr

from dashboard.components import CUSTOM_CSS
from dashboard.layout import create_dashboard
from utils.config import BASE_DIR, CACHE_DIR, GRADIO_TEMP_DIR, MODELS_DIR, OUTPUTS_DIR, UPLOADS_CACHE_DIR


def main() -> None:
    """Build and launch the Gradio dashboard application."""
    theme = gr.themes.Soft(
        primary_hue="lime",
        secondary_hue="green",
        neutral_hue="zinc",
    ).set(
        body_background_fill="#0B0F0E",
        body_background_fill_dark="#0B0F0E",
        body_text_color="#FFFFFF",
        body_text_color_dark="#FFFFFF",
        body_text_color_subdued="#9CA3AF",
        body_text_color_subdued_dark="#9CA3AF",
        background_fill_primary="#171D1A",
        background_fill_primary_dark="#171D1A",
        background_fill_secondary="#0B0F0E",
        background_fill_secondary_dark="#0B0F0E",
        color_accent="#A3E635",
        color_accent_soft="#1D2722",
        color_accent_soft_dark="#1D2722",
        border_color_accent="#A3E635",
        border_color_accent_dark="#A3E635",
        border_color_primary="#27312C",
        border_color_primary_dark="#27312C",
        block_background_fill="#171D1A",
        block_background_fill_dark="#171D1A",
        block_border_color="#27312C",
        block_border_color_dark="#27312C",
        block_radius="12px",
        block_label_background_fill="#171D1A",
        block_label_background_fill_dark="#171D1A",
        block_label_border_color="#27312C",
        block_label_border_color_dark="#27312C",
        block_label_text_color="#E5E7EB",
        block_label_text_color_dark="#E5E7EB",
        block_title_text_color="#FFFFFF",
        block_title_text_color_dark="#FFFFFF",
        block_info_text_color="#9CA3AF",
        block_info_text_color_dark="#9CA3AF",
        input_background_fill="#0B0F0E",
        input_background_fill_dark="#0B0F0E",
        input_background_fill_focus="#0B0F0E",
        input_background_fill_focus_dark="#0B0F0E",
        input_border_color="#2E3A34",
        input_border_color_dark="#2E3A34",
        input_border_color_focus="#A3E635",
        input_border_color_focus_dark="#A3E635",
        input_placeholder_color="#9CA3AF",
        input_placeholder_color_dark="#9CA3AF",
        slider_color="#A3E635",
        slider_color_dark="#A3E635",
        checkbox_background_color="#0B0F0E",
        checkbox_background_color_dark="#0B0F0E",
        checkbox_background_color_selected="#A3E635",
        checkbox_background_color_selected_dark="#A3E635",
        checkbox_border_color="#2E3A34",
        checkbox_border_color_dark="#2E3A34",
        checkbox_border_color_selected="#A3E635",
        checkbox_border_color_selected_dark="#A3E635",
        checkbox_label_text_color="#FFFFFF",
        checkbox_label_text_color_dark="#FFFFFF",
        button_primary_background_fill="#A3E635",
        button_primary_background_fill_dark="#A3E635",
        button_primary_background_fill_hover="#BEF264",
        button_primary_background_fill_hover_dark="#BEF264",
        button_primary_border_color="#A3E635",
        button_primary_border_color_dark="#A3E635",
        button_primary_text_color="#0B0F0E",
        button_primary_text_color_dark="#0B0F0E",
        button_primary_text_color_hover="#0B0F0E",
        button_primary_text_color_hover_dark="#0B0F0E",
        button_secondary_background_fill="#171D1A",
        button_secondary_background_fill_dark="#171D1A",
        button_secondary_background_fill_hover="#222B26",
        button_secondary_background_fill_hover_dark="#222B26",
        button_secondary_border_color="#2E3A34",
        button_secondary_border_color_dark="#2E3A34",
        button_secondary_text_color="#FFFFFF",
        button_secondary_text_color_dark="#FFFFFF",
        button_secondary_text_color_hover="#BEF264",
        button_secondary_text_color_hover_dark="#BEF264",
        table_border_color="#27312C",
        table_border_color_dark="#27312C",
        table_even_background_fill="#171D1A",
        table_even_background_fill_dark="#171D1A",
        table_odd_background_fill="#111614",
        table_odd_background_fill_dark="#111614",
        table_row_focus="#222B26",
        table_row_focus_dark="#222B26",
        table_text_color="#FFFFFF",
        table_text_color_dark="#FFFFFF",
        loader_color="#A3E635",
        loader_color_dark="#A3E635",
    )
    demo = create_dashboard()
    server_port = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or "7860")
    is_render_env = bool(os.environ.get("PORT") or os.environ.get("RENDER"))
    server_name = os.environ.get("GRADIO_SERVER_NAME") or ("0.0.0.0" if is_render_env else "127.0.0.1")
    allowed_paths = list(
        {str(BASE_DIR), str(CACHE_DIR), str(GRADIO_TEMP_DIR), str(UPLOADS_CACHE_DIR), str(MODELS_DIR), str(OUTPUTS_DIR)}
    )
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        theme=theme,
        css=CUSTOM_CSS,
        allowed_paths=allowed_paths,
    )


if __name__ == "__main__":
    main()
