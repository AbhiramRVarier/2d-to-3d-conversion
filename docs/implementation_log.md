# Implementation Log

## Stage 1 — Input RGB Image
- Status: implemented and uploaded to GitHub.
- Interface: ImageInput, RGBImage, load_rgb_image.
- Contract: RGB HWC uint8 [0,255], preserve dimensions, reject implicit conversions.
- Files: models/image_input.py, tests/test_image_input.py.
- Implementation commit: 65939b9e3c58bf25162dfa25a1862b7fe647dffc.
- Test commit: c5963e1b1c38e7b8e62d130b1cd707ef71a5a976.

## Stage 2 — Image Preprocessing
- Status: implemented and uploaded to GitHub; awaiting user verification/approval.
- Files: models/image_preprocessing.py, tests/test_image_preprocessing.py, requirements.txt.
- Default resize: 224 x 224, bilinear; based on the inspected PCDNet reference preprocessing code (dataset/custom_shapenet.py uses Resize([224, 224])).
- Scaling: uint8 [0,255] -> float32 [0,1] -> float32 [-1,1]. The [-1,1] choice was explicitly approved by the user and is documented as a reproduction choice, not a confirmed 2024-paper specification.
- Layout and shape: HWC -> CHW -> [1,3,224,224].
- Device: CPU by default; no GPU required.
- Local focused test result previously recorded: 20 passed; compileall completed successfully.
- Commits: implementation 0970ef629b1529858c4217555d1f8e84479c1b20; tests 985b7b18e21fe1e858fed2a44b01d9718dc46d71.

## Stage 3 — Image Encoder
- Status: implementation and tests added; awaiting user verification/approval.
- Files: models/image_encoder.py, tests/test_image_encoder.py.
- Six blocks with channels [16,32,64,128,256,512], all 3 x 3 convolution kernels.
- Retains outputs from blocks 3–6 as an ordered tuple of four native-resolution feature maps.
- Reference-guided choices: convolution counts [2,3,3,3,3,4], BatchNorm2d, ReLU, and stride 2 in the first convolution of blocks 2–6. These details are not fully specified by the 2024 paper and are documented as assumptions.
- For 224 x 224 input, expected outputs: [B,64,56,56], [B,128,28,28], [B,256,14,14], [B,512,7,7].
- Implementation commit: e7d64e04d3ebe5f931646ff8545ade8272e7e28c.
- Test commit: b81ab657d31f2862bfae8267da994ee40a10033a.

## Approval gates
- Stage 1 approval is required before treating it as frozen.
- Stage 2 approval is required before treating it as frozen.
- Stage 3 approval is required before Stage 4 or any integration with later modules begins.


## Local pipeline viewer
- Status: UI implementation added; awaiting local execution and verification.
- Files: `app.py`, `docs/app_guide.md`, `tests/test_app_helpers.py`.
- Interface: Gradio app displays Stage 1 original RGB image and validation metadata, Stage 2 preprocessed preview and tensor metadata, and Stage 3 feature maps from Blocks 3–6.
- Each feature-map panel has an independent channel selector. Display normalization is for visualization only; statistics are calculated from the original feature tensor.
- The app uses the existing model interfaces and does not alter research modules.
- The encoder uses random initialization; no trained checkpoint or training loop is included. This limitation is shown in the UI.
- Runtime: CPU by default; no GPU required.
- Verification status: not yet executed in the user's local environment or CI.
