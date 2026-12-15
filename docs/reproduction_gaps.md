# Reproduction Gaps

## Stage 1
- The 2024 paper's Section III-A and Figure 2 describe the image encoder, not image file decoding or a public image input API.
- Exact accepted image file modes, color conversion policy, data container, resizing, normalization, and tensor layout are not specified there.
- Stage 1 defines a strict engineering boundary: RGB only, HWC uint8, [0,255], no implicit conversion, no size changes.
- This contract is a documented implementation choice, not a claim about the authors' complete training preprocessing.

## Stage 2
- The inspected PCDNet reference implementation at ywcmaike/pcdnet, dataset/custom_shapenet.py, applies torchvision Resize([224,224]) followed by ToTensor() to rendered images. This supports 224x224 resize and [0,1] conversion in that reference implementation.
- The inspected GraphX-conv reference loader was previously found to use [-1,1] scaling, but that is adjacent source evidence, not conclusive proof that the 2024 PCDNetv2 authors used the same normalization.
- The user explicitly approved [-1,1] scaling for this reproduction. It is a transparent project choice, not represented as a paper-confirmed fact.
- Direct fixed-size resize does not preserve aspect ratio and may geometrically distort non-square source images.
- The reviewed evidence does not fully establish preprocessing used for every experiment. Revisit if the authors' exact training configuration or official implementation becomes available.

## Stage 3
- The 2024 paper confirms six blocks, channel widths [16,32,64,128,256,512], 3x3 kernels, and retention of feature maps from block 3 onward.
- The paper text does not fully specify convolution counts per block, activation, normalization, or exact downsampling operator/stride for every block.
- The implementation adopts the inspected historical PCDNet VGGNet layout as reference guidance: [2,3,3,3,3,4] convolutions per block, BatchNorm2d, ReLU, and stride 2 in the first convolution of blocks 2–6. Unlike that historical code, this implementation uses 3x3 kernels in every block to follow the 2024 paper.
- The encoder returns native-resolution feature maps at 1/4, 1/8, 1/16, and 1/32 input resolution for a 224x224 input. This resolution schedule follows the documented stride choice; it is not independently quoted as a paper specification.
- The exact 2024 author implementation/configuration should be checked if it becomes available; assumptions may need revision.

## Stage 4
- The paper states that every training iteration starts with a random point cloud whose projection, under fixed camera intrinsics, covers the whole image plane.
- Section IV-A.1 says default PCDNetv2-URG uses 250 points; variants without point-cloud upsampling use 2,000.
- The paper does not specify the exact random distribution, depth interval, coordinate frame convention, or numeric camera intrinsic matrix in the implementation details reviewed.
- This implementation samples projected image coordinates uniformly, samples positive depth uniformly from a configurable interval (default [1,2]), and unprojects with a pinhole camera model. Without supplied intrinsics, it assumes fx=fy=max(H,W) and a centered principal point.
- These are engineering assumptions, not paper-confirmed settings. Replace them when the authors' actual fixed intrinsics and initialization procedure are identified.

## Stage 5
- Section III-B, Fig. 2(b), and Eqs. (1)-(3) establish local point-specific feature sampling by camera projection and bilinear interpolation, global 2D-to-3D AdaIN, concatenation, and sequential FC feature embedding across four scales.
- The paper does not provide complete FC layer widths/depths, initial XYZ-to-feature projection details, feature-grid coordinate alignment convention, out-of-bounds sampling behavior, AdaIN epsilon, or the exact camera matrix in the inspected section.
- Project choices: two-layer XYZ projection to 64 dimensions; Linear-ReLU projection and Linear-ReLU-Linear-ReLU fusion MLPs; half-pixel image-to-feature coordinate scaling; grid_sample bilinear interpolation with zero padding and align_corners=True; population standard deviation and epsilon 1e-5.
- The fallback camera matrix matches Stage 4's existing assumption; it is not paper-specified.
- The optional U-Net segmentation-mask prediction branch is not part of this first encoder implementation. It can be added separately if mask-supervised experiments are in scope.
- Point-cloud feature output channel sizes follow the four image feature widths: [64,128,256,512], matching the paper's coarse-to-fine order. FC layer design is an implementation assumption.
- All assumptions should be revisited if an authoritative 2024 author configuration/source is identified.

## Not implemented
GraphX deformation, point-cloud upsampling, optional U-Net mask prediction, final reconstruction, and training remain out of scope.
