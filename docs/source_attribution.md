# Source Attribution — Stages 1–5

## Primary paper
Nguyen et al., “Single-Image 3-D Reconstruction: Rethinking Point Cloud Deformation,” IEEE TNNLS, vol. 35, no. 5, May 2024.

### Image encoder
Section III-A, Figure 2 (PDF page 4 / journal page 6616): confirms a six-block VGG-like image CNN, channel widths doubling from 16, 3x3 convolution kernels, and retention of feature maps from the third block onward. The paper describes feature-map decimation beginning at the second block but does not enumerate every layer's convolution count, activation, normalization, or exact downsampling operator in the text.

### Random initial point cloud
Section IV-A.1, Implementation Details (PDF page 7 / journal page 6619): says that at every training iteration a random point cloud is initialized so that, given fixed camera intrinsics, its projection covers the whole image plane. It specifies 250 or 2,000 initial points depending on whether the GraphX upsampling variant is used. The default model is PCDNetv2-URG, so 250 is selected here.

The paper does not specify the random sampling distribution, depth interval, coordinate frame convention, or numeric camera intrinsic matrix in that passage. Uniform image-plane sampling, positive uniform depth sampling, and fallback intrinsics are engineering assumptions, not paper-derived facts.

### Point-cloud encoder / feature fusion
Section III-B, Figure 2(b), journal pages 6616–6617 (PDF pages 4–5), Eqs. (1)–(3):
- Eq. (1): project the initial 3D points to each 2D feature map using camera intrinsics and bilinearly interpolate the four neighboring pixel features to get local point-specific features.
- Eq. (2): apply 2D-to-3D AdaIN to point features, using spatial channel mean and standard deviation from the image feature map and point-set channel mean and standard deviation from the point features.
- Eq. (3): concatenate local and global features, then use an FC layer to produce the input point feature for the next scale.
- Apply this sequentially over four image feature maps in coarse-to-fine channel order 64, 128, 256, 512.
- Figure 2(b) also shows an optional U-Net mask prediction branch; it is not included in the current core encoder module.

The paper does not fully specify FC widths/depths, XYZ feature initialization, feature-map pixel-center alignment, out-of-bounds interpolation behavior, AdaIN epsilon, or numeric camera intrinsics. These are explicitly documented project choices in models/point_cloud_encoder.py, not paper-confirmed facts.

## Repositories inspected (no source code copied)

### justanhduc/graphx-conv
- URL: https://github.com/justanhduc/graphx-conv
- Files inspected: src/networks.py, src/data_loader.py, LICENSE.
- Licence: MIT.
- Relevance: related earlier GraphX-convolution implementation. The inspected loader was previously identified as using [-1,1] scaling, but this is adjacent source evidence and not conclusive proof of the 2024 PCDNetv2 preprocessing.
- Modifications: none; source inspected only.

### ywcmaike/pcdnet
- URL: https://github.com/ywcmaike/pcdnet
- Files inspected: model/image_model.py, model/pcdnet.py, dataset/custom_shapenet.py, README.md.
- Licence: no licence file or licence declaration was identified in the repository tree inspected.
- Relevant preprocessing: dataset/custom_shapenet.py defines torchvision Resize([224,224]) followed by ToTensor() for rendered RGB images. This supports the fixed 224x224 resize and [0,1] tensor conversion in that inspected reference implementation. It does not establish exact preprocessing of the 2024 paper.
- Relevant encoder: model/image_model.py defines a VGGNet with six blocks, channels [16,32,64,128,256,512], Conv-BatchNorm-ReLU layers, and stride-2 convolutions in blocks 2–6. Its historical implementation uses 5x5 kernels in blocks 5 and 6, unlike the 2024 paper's explicit statement that all layers use 3x3 kernels. It is used only as architectural reference, not definitive PCDNetv2 source.
- Modifications: none; source inspected only.

## Stage 2 project choices
- Default resize: 224x224, bilinear interpolation, following the inspected PCDNet reference transform.
- Normalization: [-1,1], explicitly approved by the user. It is documented as a project choice because the inspected PCDNet transform itself yields [0,1], and reviewed evidence does not conclusively establish the 2024 model's exact normalization.

## Stage 3 project choices
- Convolutions per block: [2,3,3,3,3,4], following the inspected historical PCDNet VGGNet block layout.
- BatchNorm2d and ReLU after each convolution, following the same reference implementation.
- Stride-2 first convolution in blocks 2–6, following the same reference implementation.
- Every convolution uses 3x3 kernels to follow the 2024 paper, deliberately differing from the historical reference's 5x5 kernels in its final two blocks.
- These details are explicit reproduction choices because the 2024 paper does not fully specify them in the text. No reference implementation code has been copied.

## Stage 4 project choices
- Point count: 250 for the paper's default PCDNetv2-URG upsampling variant; 2,000 applies to variants without point-cloud upsampling.
- Uniform projected image-plane sampling and positive uniform depth sampling are implementation assumptions.
- Default depth range [1.0,2.0] and fallback pinhole intrinsics fx=fy=max(H,W), principal point at image center are assumptions exposed as configuration.
- No source code has been copied.

## Stage 5 project choices
- XYZ initialization: two Linear-ReLU layers mapping 3 -> 64 -> 64.
- Per-scale feature projection: Linear-ReLU to align incoming point features with the current feature-map channel count.
- Fusion MLP: concatenate local/global 2C features, then Linear-ReLU-Linear-ReLU to the next scale width.
- Feature grid uses half-pixel coordinate scaling, grid_sample bilinear interpolation, zero padding, align_corners=True.
- AdaIN uses population standard deviation and epsilon 1e-5.
- These are engineering choices because the paper specifies the operations but not all numerical implementation details.
