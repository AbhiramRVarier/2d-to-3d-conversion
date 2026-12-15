# Implementation Log

## Stage 4 — Random Initial Point Cloud
- Status: implementation and tests added; awaiting local verification.
- Files: models/random_point_cloud.py, tests/test_random_point_cloud.py.
- Default count: 250, matching the paper's default PCDNetv2-URG upsampling variant. The paper also reports 2,000 for variants without upsampling.
- Samples projected image-plane coordinates uniformly and unprojects them using pinhole camera intrinsics and positive depth.
- Default depth range [1.0,2.0] and fallback centered camera intrinsics are configurable engineering assumptions, not paper-specified values.
- Configurable seed makes the generated sequence reproducible.
- Stage 4 stops at XYZ initialization; projection onto image feature maps is a later stage.

Earlier stages and the local Gradio viewer remain documented in their respective files. Stages 3–4 still require local test execution before being treated as verified.
