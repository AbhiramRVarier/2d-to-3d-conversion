# Local Pipeline Viewer

The Gradio interface displays the outputs of the first three implemented stages without changing the research modules.

## Setup

From the repository root:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio in your browser (normally `http://127.0.0.1:7860`).

## What it displays

1. **Stage 1 — Input RGB image:** the original uploaded file is passed to `ImageInput.load_file`. Non-RGB modes are rejected rather than silently converted.
2. **Stage 2 — Preprocessing:** the existing `ImagePreprocessor` produces a CPU float32 tensor shaped `[1, 3, 224, 224]`, scaled to `[-1, 1]`. The preview reverses this scaling for display only.
3. **Stage 3 — Image encoder:** the existing `ImageEncoder` returns feature maps from Blocks 3–6. Each panel initially displays channel 0; use the corresponding slider to inspect another channel.

The activation preview is independently min-max normalized per channel for visibility. The reported minimum, maximum, and mean are computed from the original activation tensor, not the display image.

## Important limitation

The encoder is instantiated with its current random initialization. No trained checkpoint is loaded, and this interface does not train the model. Stage 3 images are therefore untrained activations and must not be interpreted as meaningful learned object features.

The app runs on CPU by default. It does not implement Stage 4, point-cloud generation, training, checkpoint loading, or model evaluation.

## Separation from research code

`app.py` is a presentation layer. It calls the public Stage 1, Stage 2, and Stage 3 interfaces and does not duplicate their processing logic.
