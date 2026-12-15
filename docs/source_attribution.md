# Source Attribution — Stages 1–3

## Primary paper
Nguyen et al., “Single-Image 3-D Reconstruction: Rethinking Point Cloud Deformation,” IEEE TNNLS, vol. 35, no. 5, May 2024, Section III-A, Figure 2 (PDF page 4 / journal page 6616). The paper confirms a six-block VGG-like image CNN, channel widths doubling from 16, 3 x 3 convolution kernels, and retention of feature maps from the third block onward. It says feature maps are four-times decimated from the second block onward, but does not enumerate every layer's convolution count, activation, normalization, or exact downsampling operator in the text.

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
- Relevant encoder: model/image_model.py defines a VGGNet with six blocks, channels [16,32,64,128,256,512], Conv-BatchNorm-ReLU layers, and stride-2 convolutions in blocks 2–6. Its historical implementation uses 5 x 5 kernels in blocks 5 and 6, unlike the 2024 paper's explicit statement that all layers use 3 x 3 kernels. It is therefore used only as architectural reference for block layout, not copied or treated as definitive PCDNetv2 source.
- Modifications: none; source inspected only. No code copied or adapted.

## Stage 2 project choices
- Default resize: 224 x 224, bilinear interpolation, following the inspected PCDNet reference transform.
- Normalization: [-1,1], explicitly approved by the user for this reproduction. It is documented as a project choice because the inspected PCDNet transform itself yields [0,1], and the reviewed evidence does not conclusively establish the 2024 model's exact normalization.

## Stage 3 project choices
- Convolutions per block: [2,3,3,3,3,4], following the inspected historical PCDNet VGGNet block layout.
- BatchNorm2d and ReLU after each convolution, following the same reference implementation.
- Stride-2 first convolution in blocks 2–6, following the same reference implementation.
- Every convolution uses 3 x 3 kernels to follow the 2024 paper, deliberately differing from the historical reference's 5 x 5 kernels in its final two blocks.
- These details are explicit reproduction choices because the 2024 paper does not fully specify them in the text. No reference implementation code has been copied.
