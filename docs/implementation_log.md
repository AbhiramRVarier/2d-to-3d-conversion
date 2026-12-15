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
- Layout and shape: HWC -> CHW -> [1,3,H,W].
- Device: CPU by default; no GPU required.
- Local focused test result: 20 passed; compileall completed successfully.
- Commits: implementation 0970ef629b1529858c4217555d1f8e84479c1b20; tests 985b7b18e21fe1e858fed2a44b01d9718dc46d71; requirements 06b5011b80ec150b1a96752c57fb9926612a74c6.

## Approval gates
- Stage 1 approval is required before treating it as frozen.
- Stage 2 approval is required before Stage 3 begins.
- Stage 3 has not been implemented.
