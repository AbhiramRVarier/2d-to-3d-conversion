"""Local Gradio viewer for PCDNetv2 pipeline Stages 1–4.

Run from the repository root with: python app.py
The research modules remain independent of this UI.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import gradio as gr
import numpy as np
import plotly.graph_objects as go
import torch

from models.image_encoder import ImageEncoder
from models.image_input import ImageInput
from models.image_preprocessing import ImagePreprocessor
from models.random_point_cloud import RandomPointCloudGenerator


IMAGE_INPUT = ImageInput()
PREPROCESSOR = ImagePreprocessor(image_size=224)
ENCODER = ImageEncoder().cpu().eval()
POINT_CLOUD_GENERATOR = RandomPointCloudGenerator(num_points=250, seed=42)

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
    rendered: list[object] = []
    for feature, channel in zip(features, (channel3, channel4, channel5, channel6)):
        rendered.extend(_display_activation(feature, int(channel)))
    return tuple(rendered)


def build_point_cloud_figure(points: torch.Tensor) -> go.Figure:
    """Create an interactive 3-D scatter plot from an [N,3] XYZ tensor."""
    if not isinstance(points, torch.Tensor) or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be a torch.Tensor with shape [N,3]")
    xyz = points.detach().to(device="cpu", dtype=torch.float32).numpy()
    figure = go.Figure(
        data=[go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
            mode="markers",
            marker={"size": 3, "opacity": 0.85},
            name="Initial points",
            hovertemplate="x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>",
        )]
    )
    figure.update_layout(
        title=f"Random initial point cloud — {len(xyz)} points",
        scene={
            "xaxis_title": "X (camera coordinates)",
            "yaxis_title": "Y (camera coordinates)",
            "zaxis_title": "Z / depth",
            "aspectmode": "data",
        },
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
        height=520,
    )
    return figure


def run_pipeline(file_path: str | None):
    """Run Stage 1 -> Stage 4 for one uploaded image."""
    if not file_path:
        return (
            None, "Upload an image to begin.",
            None, "Waiting for a valid Stage 1 image.",
            None, "Not available.", None, "Not available.",
            None, "Not available.", None, "Not available.",
            None, None, "Not available.",
        )
    try:
        rgb_image = IMAGE_INPUT.load_file(Path(file_path))
        stage1_display = rgb_image.pixels.copy()
        stage1_info = (
            f"Validation: passed\nDimensions: {rgb_image.width} × {rgb_image.height}\n"
            f"Format: RGB | dtype: {rgb_image.dtype} | range: [0, 255]"
        )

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

        with torch.inference_mode():
            features = ENCODER(preprocessed)
        features = tuple(feature.detach().cpu() for feature in features)
        feature_outputs = render_feature_channels(features, 0, 0, 0, 0)

        # Stage 4 uses the model's 224x224 image plane. The fixed seed makes
        # the website preview stable between runs; training must resample each iteration.
        points = POINT_CLOUD_GENERATOR.generate(image_size=(224, 224))
        point_figure = build_point_cloud_figure(points)
        point_info = (
            f"Points: {points.shape[0]}\nCoordinates: XYZ in camera frame\n"
            f"Tensor: {tuple(points.shape)} | dtype: {points.dtype}\n"
            f"Depth range: [{points[:, 2].min().item():.3f}, "
            f"{points[:, 2].max().item():.3f}]\n"
            "Visualization only: not a trained or reconstructed object shape."
        )
        return (
            stage1_display, stage1_info, stage2_display, stage2_info,
            *feature_outputs, features, point_figure, point_info,
        )
    except Exception as exc:
        message = f"Pipeline stopped: {type(exc).__name__}: {exc}"
        return (
            None, message, None, "Stage 2 not run.",
            None, "Stage 3 not run.", None, "Stage 3 not run.",
            None, "Stage 3 not run.", None, "Stage 3 not run.",
            None, None, "Stage 4 not run.",
        )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="PCDNetv2 — Stages 1–4 Viewer") as demo:
        gr.Markdown(
            "# PCDNetv2 — Image Pipeline Viewer\n"
            "Upload an image to inspect the outputs of the implemented pipeline stages."
        )
        gr.Markdown(
            "**Important:** Stage 3 uses randomly initialized, untrained encoder weights. "
            "Stage 4 displays a randomly initialized 3-D point cloud, not a reconstruction "
            "of the uploaded object. No training or checkpoint loading is performed."
        )
        upload = gr.File(
            label="Input image", file_count="single",
            file_types=[".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"],
            type="filepath",
        )
        run_button = gr.Button("Run stages 1–4", variant="primary")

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
        gr.Markdown("Inspect one channel from each retained feature map using its slider.")
        features_state = gr.State(None)
        image_outputs, info_outputs, sliders = [], [], []
        for block_name, channel_count in BLOCKS:
            with gr.Row():
                with gr.Column(scale=3):
                    image = gr.Image(label=f"{block_name} activation", type="numpy")
                    image_outputs.append(image)
                with gr.Column(scale=2):
                    slider = gr.Slider(
                        minimum=0, maximum=channel_count - 1, step=1, value=0,
                        label=f"{block_name} channel (0–{channel_count - 1})",
                    )
                    info = gr.Textbox(label=f"{block_name} details", lines=3, interactive=False)
                    sliders.append(slider)
                    info_outputs.append(info)

        gr.Markdown("## Stage 4 — Random initial point cloud")
        gr.Markdown(
            "The plot shows the 250 randomly initialized XYZ points in camera coordinates. "
            "Drag to rotate, scroll to zoom, and hover over points for coordinates. "
            "This is the initial point set, not a predicted 3-D object."
        )
        point_cloud_plot = gr.Plot(label="3-D random point cloud")
        point_cloud_info = gr.Textbox(label="Point cloud details", lines=5, interactive=False)

        feature_outputs = [item for pair in zip(image_outputs, info_outputs) for item in pair]
        run_button.click(
            fn=run_pipeline, inputs=[upload],
            outputs=[
                stage1_image, stage1_info, stage2_image, stage2_info,
                *feature_outputs, features_state, point_cloud_plot, point_cloud_info,
            ],
        )
        for slider in sliders:
            slider.change(
                fn=render_feature_channels,
                inputs=[features_state, *sliders],
                outputs=feature_outputs,
            )

        gr.Markdown(
            "**Pipeline contract:** Stage 1 validates RGB input; Stage 2 resizes to 224 × 224 "
            "and scales to [-1, 1]; Stage 3 returns Blocks 3–6; Stage 4 initializes 250 "
            "random points. Stage 4 camera/depth sampling details are documented assumptions."
        )
    return demo


if __name__ == "__main__":
    build_app().launch()
