# Reproduction Gaps

## Stages 1–3
- Image decoding, exact preprocessing, normalization, and complete CNN block details are not fully specified in the 2024 paper. See architecture.md and source_attribution.md for implemented choices.
- The six-block image encoder confirms channel widths [16,32,64,128,256,512], 3x3 kernels, and retention from block 3 onward. Convolution counts, BatchNorm/ReLU and exact downsampling are reference-guided assumptions.

## Stage 4
- The paper states that every training iteration starts with a random point cloud whose projection, under fixed camera intrinsics, covers the whole image plane.
- Section IV-A.1 says default PCDNetv2-URG uses 250 points; variants without point-cloud upsampling use 2,000.
- The paper does not specify the exact random distribution, depth interval, coordinate frame convention, or numeric camera intrinsic matrix in the implementation details reviewed.
- This implementation samples projected image coordinates uniformly, samples positive depth uniformly from a configurable interval (default [1,2]), and unprojects with a pinhole camera model. Without supplied intrinsics, it assumes fx=fy=max(H,W) and a centered principal point.
- These are engineering assumptions, not paper-confirmed settings. Replace them when the authors' actual fixed intrinsics and initialization procedure are identified.

## Not implemented
Point projection into feature maps, point-specific feature extraction, point-cloud encoder, feature fusion, AdaIN, embedding modules, MLP, graph deformation, decoder, and training remain out of scope.
