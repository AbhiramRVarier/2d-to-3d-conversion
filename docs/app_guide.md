# Local Pipeline Viewer

## Setup
From the repository root:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio (normally http://127.0.0.1:7860).

## What it displays
1. **Stage 1 — Input RGB image:** validates the original uploaded file without silently converting non-RGB modes.
2. **Stage 2 — Preprocessing:** resizes to 224x224 and produces a CPU float32 tensor in [-1,1].
3. **Stage 3 — Image encoder:** shows feature maps from Blocks 3–6, with channel sliders.
4. **Stage 4 — Random initial point cloud:** displays an interactive 3-D Plotly scatter plot of the 250 initial XYZ points. Rotate by dragging, zoom by scrolling, and hover to inspect coordinates.

The Stage 4 website preview uses a fixed seed so the same cloud is shown consistently between runs. This is only for visualization. The research paper describes random initialization at every training iteration; a training pipeline should generate a fresh cloud per iteration rather than reuse this UI preview.

## Important limitations
- Stage 3 encoder weights are randomly initialized. No trained checkpoint is loaded; feature maps are untrained activations.
- Stage 4 is an initial random point set, not a reconstructed object or a prediction.
- The default depth range and fallback camera intrinsics are explicit project assumptions because the paper does not specify their numeric values in the cited implementation details.
- The app runs on CPU by default and does not train, evaluate, or load a model checkpoint.

## Separation from research code
`app.py` is a presentation layer. It calls the Stage 1–4 module interfaces and does not duplicate their processing logic.
