# Source Attribution — Stages 1 and 2

## Primary paper
Nguyen et al., “Single-Image 3-D Reconstruction: Rethinking Point Cloud Deformation,” IEEE TNNLS, vol. 35, no. 5, May 2024, Section III-A, Figure 2 (PDF page 4 / journal page 6616). The paper describes the image encoder at a high level; it does not fully define this input/preprocessing API.

## Repositories inspected (no source code copied)

### justanhduc/graphx-conv
- URL: https://github.com/justanhduc/graphx-conv
- Files inspected: src/networks.py, src/data_loader.py, LICENSE.
- Licence: MIT.
- Relevance: related earlier GraphX-convolution implementation. The inspected loader was previously identified as using [-1,1] scaling, but this is adjacent source evidence and not conclusive proof of the 2024 PCDNetv2 preprocessing.
- Modifications: none; source inspected only.

### ywcmaike/pcdnet
- URL: https://github.com/ywcmaike/pcdnet
- Owner: ywcmaike.
- Files inspected: model/image_model.py, model/pcdnet.py, dataset/custom_shapenet.py, README.md.
- Licence: no licence file or licence declaration was identified in the repository tree inspected.
- Relevant preprocessing: dataset/custom_shapenet.py defines torchvision transforms.Resize([224, 224]) followed by transforms.ToTensor() for rendered RGB images. This supports the fixed 224 x 224 resize and [0,1] tensor conversion in that inspected reference implementation. It does not establish the exact preprocessing of the 2024 paper.
- Modifications: none; source inspected only. No code copied.
- Relevance: historical related PCDNet implementation; not treated as definitive PCDNetv2 preprocessing authority.

## Stage 2 project choices
- Default resize: 224 x 224, bilinear interpolation, following the inspected PCDNet reference transform.
- Normalization: [-1,1], explicitly approved by the user for this reproduction. It is documented as a project choice because the inspected PCDNet transform itself yields [0,1], and the reviewed evidence does not conclusively establish the 2024 model's exact normalization.
- No third-party implementation code has been copied or adapted.
