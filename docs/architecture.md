# Architecture — Stages 1–4

## Stage 1: RGB input
Stage 1 accepts and validates a source RGB image. It performs no resizing, normalization, channel reordering, or tensor conversion.

Interface:
- ImageInput.load(source) -> RGBImage
- ImageInput.load_file(path) -> RGBImage
- load_rgb_image(source) -> RGBImage

RGBImage.pixels is an immutable, contiguous NumPy array in HWC layout, RGB channel order, uint8 dtype, and [0, 255] value range. Original dimensions are preserved.

Accepted inputs are local paths whose decoded Pillow mode is exactly RGB, Pillow RGB images, and uint8 NumPy arrays shaped [H, W, 3]. Grayscale, RGBA, palette, CMYK, corrupted, missing, float, malformed arrays, and unsupported input types are rejected. No implicit color conversion occurs.

## Stage 2: image preprocessing
Interface:
- ImagePreprocessor(image_size=224).preprocess(rgb_image) -> torch.Tensor
- preprocess_image(rgb_image, image_size=224) -> torch.Tensor

Input contract: Stage 1 RGBImage, HWC, RGB, uint8, [0, 255].

Default operations:
1. Resize directly to 224 x 224 using Pillow bilinear interpolation, following the inspected PCDNet reference dataset pipeline's Resize([224,224]).
2. Convert uint8 pixels to float32.
3. Scale [0,255] to [0,1].
4. Scale [0,1] to [-1,1] using x * 2 - 1. This is the explicitly approved project choice, not an unambiguous 2024-paper specification.
5. Reorder HWC to CHW, make contiguous, and add a batch dimension.

Default output: CPU torch.float32 [1,3,224,224], RGB, values [-1,1]. Target size is configurable. Direct resize does not preserve aspect ratio.

## Stage 3: multiscale image encoder
Interface:
- ImageEncoder().forward(image_batch) -> (block3, block4, block5, block6)
- encode_image(image_batch) -> same tuple, using a freshly initialized encoder.

Input: float32 NCHW RGB tensor, normally Stage 2 output; batches and spatial sizes of at least 32x32 are accepted.

Paper-confirmed (Nguyen et al., 2024, Section III-A, Figure 2):
- Six VGG-like blocks.
- Channel widths: 16, 32, 64, 128, 256, 512.
- All convolution kernels are 3x3.
- Feature maps from block 3 onward are retained.
- The paper describes feature-map decimation beginning at block 2, but does not fully specify each layer's stride/pooling operation.

Reference-guided project choices, not fully specified by the paper:
- Convolutions per block: 2, 3, 3, 3, 3, 4.
- Each convolution is followed by BatchNorm2d and ReLU.
- First convolution of blocks 2–6 uses stride 2; all others use stride 1.
- No max-pooling.
- Kaiming normal convolution initialization; BatchNorm scale/bias initialize to 1/0.

For 224x224 input, retained features:
- block 3: [B,64,56,56]
- block 4: [B,128,28,28]
- block 5: [B,256,14,14]
- block 6: [B,512,7,7]

The encoder returns these four tensors as an ordered tuple. It does not resize/concatenate them or implement point-cloud processing or feature fusion.

## Stage 4: random initial point cloud
Interface:
- RandomPointCloudGenerator(num_points=250, seed=None, depth_range=(1.0,2.0)).generate(image_size=224, camera_intrinsics=None) -> torch.Tensor
- generate_random_point_cloud(...) -> same output using a fresh generator.

Output: CPU float32 tensor [N,3], XYZ coordinates in camera coordinates, positive depth.

Paper-confirmed (Section IV-A.1):
- At every training iteration, initialize a random point cloud whose projection under fixed camera intrinsics covers the whole image plane.
- Default PCDNetv2-URG upsampling variant uses 250 points; variants without upsampling use 2,000.

Explicit assumptions because the paper does not give the sampling formula or numeric camera values:
- Sample projected pixel coordinates uniformly over the full image rectangle.
- Sample positive depth uniformly from [1.0,2.0] by default; configurable.
- Unproject (u,v,z) through a pinhole camera matrix.
- If intrinsics are omitted, assume fx=fy=max(H,W), with principal point at image center. Supply the actual fixed camera matrix when known.
- A configurable seed provides reproducibility.

This is an engineering interpretation, not a claim that the paper specifies this exact distribution or depth range. Stage 4 ends at XYZ initialization; projection onto feature maps and point-specific feature extraction are later modules.

## Stage boundaries
Stage 4 ends at random XYZ initialization. Point projection into feature maps, point-specific feature extraction, point-cloud encoder, global feature fusion, AdaIN, embedding modules, deformation, decoder, and training remain out of scope.
