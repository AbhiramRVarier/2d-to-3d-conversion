"""Local Gradio viewer for the first three PCDNetv2 pipeline stages.

Run from the repository root with: python app.py
The research modules remain independent of this UI.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import gradio as gr
import numpy as np
import torch

from models.image_encoder import ImageEncoder
from models.image_input import ImageInput
from models.image_preprocessing import ImagePreprocessor


# The viewer runs on CPU by default; no CUDA installation is required.
IMAGE_INPUT = ImageInput()
PREPROCESSOR = ImagePreprocessor(image_size=224)
ENCODER = ImageEncoder().cpu().eval()

BLOCKS = (
    ("Block 3", 64),
    ("Block 4", 128),
    ("Block 5", 256),
    ("Block 6", 512),
)


def _display_activation(feature: torch.Tensor, channel: int) -> tuple[np.ndarray, str]:
    """Convert one feature channel to a display-only grayscale RGB image."""
    if feature.ndim != 4 or feature.shape[0] < 1:
        raise ValueError(f"Expected a non-empty NCHW feature tensor; got {tuple(feature.shape)}")
    if isinstance(channel, bool) or not isinstance(channel, int):
        channel = int(channel)
    if channel < 0 or channel >= feature.shape[1]:
        raise ValueError(f"Channel {channel} is outside [0, {feature.shape[1] - 1}]")

    activation = feature[0, channel].detach().to(device="cpu", dtype=torch.float32).numpy()
    minimum = float(np.min(activation))
    maximum = float(np.max(activation))
    mean = float(np.mean(activation))

    # Per-channel min-max scaling is only for visibility, not model computation.
    if maximum > minimum:
        visible = (activation - minimum) / (maximum - minimum)
    else:
        visible = np.zeros_like(activation, dtype=np.float32)
    grayscale = np.rint(visible * 255.0).astype(np.uint8)
    rgb = np.repeat(grayscale[..., np.newaxis], 3, axis=2)

    details = (
        f"Tensor: {tuple(feature.shape)} | channel: {channel}\n"
        f"Activation min: {minimum:.6f} | max: {maximum:.6f} | mean: {mean:.6f}\n"
        "Display: per-channel min-max normalized grayscale (visualization only)"
    )
    return rgb, details


def render_feature_channels(
    features: Sequence[torch.Tensor] | None,
    channel3: float = 0,
    channel4: float = 0,
    channel5: float = 0,
    channel6: float = 0,
):
    """Render the selected channel from each retained encoder block."""
    if not features or len(features) != 4:
        return (None, "Run the pipeline to view features.") * 4

    selected = (channel3, channel4, channel5, channel6)
    rendered: list[object] = []
    for feature, channel in zip(features, selected):
        rendered.extend(_display_activation(feature, int(channel)))
    return tuple(rendered)


def run_pipeline(file_path: str | None):
    """Run Stage 1 -> Stage 2 -> Stage 3 for one uploaded image."""
    if not file_path:
        return (
            None, "Upload an image to begin.",
            None, "Waiting for a valid Stage 1 image.",
            None, "Not available.", None, "Not available.",
            None, "Not available.", None, "Not available.",
            None,
        )

    try:
        # Stage 1: strict RGB validation. The File component passes the original
        # file path, so grayscale/RGBA/palette images are not silently converted.
        rgb_image = IMAGE_INPUT.load_file(Path(file_path))
        stage1_display = rgb_image.pixels.copy()
        stage1_info = (
            f"Validation: passed\nDimensions: {rgb_image.width} × {rgb_image.height}\n"
            f"Format: RGB | dtype: {rgb_image.dtype} | range: [0, 255]"
        )

        # Stage 2: exactly the same preprocessing API used by the model pipeline.
        preprocessed = PREPROCESSOR.preprocess(rgb_image)
        stage2_array = preprocessed[0].permute(1, 2, 0).cpu().numpy()
        stage2_display = np.rint(
            np.clip((stage2_array + 1.0) * 127.5, 0.0, 255.0)
        ).astype(np.uint8)
        stage2_info = (
            f"Tensor shape: {tuple(preprocessed.shape)}\n"
            f"dtype: {preprocessed.dtype} | device: {preprocessed.device}\n"
            f"Model input range: [-1, 1] | actual min: {preprocessed.min().item():.4f} "
            f"| max: {preprocessed.max().item():.4f}"
        )

        # Stage 3: inference only. These weights are freshly initialized, not trained.
        with torch.inference_mode():
            features = ENCODER(preprocessed)
        features = tuple(feature.detach().cpu() for feature in features)
        feature_outputs = render_feature_channels(features, 0, 0, 0, 0)

        return (
            stage1_display, stage1_info,
            stage2_display, stage2_info,
            *feature_outputs,
            features,
        )
    except Exception as exc:
        message = f"Pipeline stopped: {type(exc).__name__}: {exc}"
        return (
            None, message,
            None, "Stage 2 not run.",
            None, "Stage 3 not run.", None, "Stage 3 not run.",
            None, "Stage 3 not run.", None, "Stage 3 not run.",
            None,
        )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="PCDNetv2 — Stages 1–3 Viewer") as demo:
        gr.Markdown(
            "# PCDNetv2 — Image Pipeline Viewer\n"
            "Upload an image to inspect the output of each implemented stage."
        )
        gr.Markdown(
            "**Important:** the Stage 3 encoder currently has random initial weights. "
            "Its feature maps are untrained activations, not learned semantic features. "
            "This interface does not train the network or load a checkpoint."
        )

        upload = gr.File(
            label="Input image",
            file_count="single",
            file_types=[".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"],
            type="filepath",
        )
        run_button = gr.Button("Run stages 1–3", variant="primary")

        with gr.Row():
            with gr.Column():
                gr.Markdown("## Stage 1 — Input RGB image")
                stage1_image = gr.Image(label="Validated original image", type="numpy")
                stage1_info = gr.Textbox(label="Stage 1 details", lines=4, interactive=False)
            with gr.Column():
                gr.Markdown("## Stage 2 — Preprocessing")
                stage2_image = gr.Image(label="224 × 224 model input (display restored)", type="numpy")
                stage2_info = gr.Textbox(label="Stage 2 tensor details", lines=4, interactive=False)

        gr.Markdown("## Stage 3 — Image encoder feature maps")
        gr.Markdown(
            "Each panel shows one channel from that block. Use its slider to inspect "
            "other channels. The grayscale image is independently normalized for display."
        )
        features_state = gr.State(None)

        image_outputs = []
        info_outputs = []
        sliders = []
        for block_name, channel_count in BLOCKS:
            with gr.Row():
                with gr.Column(scale=3):
                    image = gr.Image(label=f"{block_name} activation", type="numpy")
                    image_outputs.append(image)
                with gr.Column(scale=2):
                    slider = gr.Slider(
                        minimum=0,
                        maximum=channel_count - 1,
                        step=1,
                        value=0,
                        label=f"{block_name} channel (0–{channel_count - 1})",
                    )
                    info = gr.Textbox(label=f"{block_name} details", lines=3, interactive=False)
                    sliders.append(slider)
                    info_outputs.append(info)

        run_button.click(
            fn=run_pipeline,
            inputs=[upload],
            outputs=[
                stage1_image, stage1_info, stage2_image, stage2_info,
                *[item for pair in zip(image_outputs, info_outputs) for item in pair],
                features_state,
            ],
        )

        for slider in sliders:
            slider.change(
                fn=render_feature_channels,
                inputs=[features_state, *sliders],
                outputs=[item for pair in zip(image_outputs, info_outputs) for item in pair],
            )

        gr.Markdown(
            "**Pipeline contract:** Stage 1 accepts only RGB files; Stage 2 resizes to "
            "224 × 224 and scales to [-1, 1]; Stage 3 returns native-resolution maps "
            "from Blocks 3–6. No later point-cloud stages are included."
        )

    return demo


if __name__ == "__main__":
    build_app().launch()
