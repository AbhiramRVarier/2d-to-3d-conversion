# Source Attribution — Stages 1–4

## Primary paper
Nguyen et al., “Single-Image 3-D Reconstruction: Rethinking Point Cloud Deformation,” IEEE TNNLS, vol. 35, no. 5, May 2024.

### Image encoder
Section III-A, Figure 2 (PDF page 4 / journal page 6616): confirms a six-block VGG-like CNN, channel widths doubling from 16, 3x3 kernels, and retention of feature maps from block 3 onward. It does not enumerate every layer's convolution count, activation, normalization, or exact downsampling operator.

### Random initial point cloud
Section IV-A.1, Implementation Details (PDF page 7 / journal page 6619): says that at every training iteration a random point cloud is initialized so that, given fixed camera intrinsics, its projection covers the whole image plane. It specifies 250 or 2,000 points depending on whether the GraphX upsampling variant is used. The default model is PCDNetv2-URG, so 250 is selected here.

The paper does not specify the random sampling distribution, depth interval, coordinate frame convention, or numeric camera intrinsic matrix in that passage. Uniform image-plane sampling, positive uniform depth sampling, and fallback intrinsics are engineering assumptions, not paper-derived facts.

## Reference repositories
- justanhduc/graphx-conv: https://github.com/justanhduc/graphx-conv — related earlier GraphX implementation inspected; no code copied.
- ywcmaike/pcdnet: https://github.com/ywcmaike/pcdnet — historical PCDNet implementation inspected for reference-guided image encoder layout and preprocessing; no code copied.

## Stage 4 project choices
- Point count: 250 for the paper's default PCDNetv2-URG upsampling variant; 2,000 applies to variants without point-cloud upsampling.
- Uniform projected image-plane sampling and positive uniform depth sampling are implementation assumptions.
- Default depth range [1.0,2.0] and fallback pinhole intrinsics fx=fy=max(H,W), principal point at image center are assumptions exposed as configuration.
- No source code has been copied.
