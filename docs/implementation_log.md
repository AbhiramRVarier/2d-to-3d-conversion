# Implementation Log

## Stage 1 — Input RGB Image
- Status: implemented and uploaded to GitHub.
- Interface: ImageInput, RGBImage, load_rgb_image.
- Contract: RGB HWC uint8 [0,255], preserve dimensions, reject implicit conversions.
- Files: models/image_input.py, tests/test_image_input.py.
- Implementation commit: 65939b9e3c58bf25162dfa25a1862b7fe647dffc.
- Test commit: c5963e1b1c38e7b8e62d130b1cd707ef71a5a976.

## Stage 2 — Image Preprocessing
- Status: implemented and uploaded; awaiting user verification/approval.
- Files: models/image_preprocessing.py, tests/test_image_preprocessing.py, requirements.txt.
- Default resize: 224x224, bilinear; based on inspected PCDNet reference preprocessing.
- Scaling: uint8 [0,255] -> float32 [0,1] -> float32 [-1,1]. The [-1,1] choice was explicitly approved and is a reproduction choice, not confirmed paper specification.
- Layout and shape: HWC -> CHW -> [1,3,224,224].
- Device: CPU by default.
- Previously recorded local test result: 20 passed; compileall successful. User should verify locally.

## Stage 3 — Image Encoder
- Status: implementation and tests added; awaiting user verification/approval.
- Files: models/image_encoder.py, tests/test_image_encoder.py.
- Six blocks with channels [16,32,64,128,256,512], all 3x3 kernels.
- Retains outputs from blocks 3–6 as an ordered tuple of four native-resolution feature maps.
- Reference-guided choices: convolution counts [2,3,3,3,3,4], BatchNorm2d, ReLU, and stride 2 in the first convolution of blocks 2–6. These details are not fully specified by the 2024 paper and are documented as assumptions.
- For 224x224 input, expected outputs: [B,64,56,56], [B,128,28,28], [B,256,14,14], [B,512,7,7].
- Implementation commit: e7d64e04d3ebe5f931646ff8545ade8272e7e28c.
- Test commit: b81ab657d31f2862bfae8267da994ee40a10033a.

## Stage 4 — Random Initial Point Cloud
- Status: implementation and tests added; awaiting local verification.
- Files: models/random_point_cloud.py, tests/test_random_point_cloud.py.
- Default point count: 250, matching the paper's default PCDNetv2-URG upsampling variant; 2,000 applies to variants without upsampling.
- Samples projected image-plane coordinates uniformly, then unprojects them using pinhole camera intrinsics and positive depth.
- Default depth range [1.0,2.0] and fallback centered camera intrinsics are configurable engineering assumptions, not paper-specified values.
- A configurable seed makes the generated sequence reproducible.
- Stage 4 stops at XYZ initialization; projection onto image feature maps is a later module.

## Stage 5 — Point Cloud Encoder / Feature Fusion
- Status: implementation and tests added; awaiting local verification.
- Files: models/point_cloud_encoder.py, tests/test_point_cloud_encoder.py.
- Implements camera projection, multiscale bilinear local feature sampling, 2D-to-3D AdaIN, local/global concatenation, and sequential point-feature embedding at widths 64, 128, 256, 512.
- The optional U-Net mask prediction branch is excluded.
- FC topology, feature-grid alignment, padding, and AdaIN epsilon are implementation assumptions documented in architecture.md and reproduction_gaps.md.
- Implementation commit: cf2e8f26c273f189bca381d5298888be9f6b6884.
- Test commit: 97a478df9859b928cfde88bbe3591ec25970a88b.

## Approval gates
Each stage should be reviewed and locally tested before it is treated as frozen.

## Local pipeline viewer
- Status: UI implementation added; awaiting local execution and verification.
- Files: app.py, docs/app_guide.md, tests/test_app_helpers.py.
- Interface: Gradio app displays Stage 1 original RGB image and validation metadata, Stage 2 preprocessed preview and tensor metadata, and Stage 3 feature maps from Blocks 3–6.
- Each feature-map panel has an independent channel selector. Display normalization is for visualization only; statistics are calculated from the original feature tensor.
- The app uses the existing model interfaces and does not alter research modules.
- The encoder uses random initialization; no trained checkpoint or training loop is included. This limitation is shown in the UI.
- Runtime: CPU by default; no GPU required.
