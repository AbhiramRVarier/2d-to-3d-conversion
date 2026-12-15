# Architecture — Stages 1–3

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

Default operations, in order:
1. Resize directly to 224 x 224 using Pillow bilinear interpolation. This matches the inspected PCDNet reference dataset pipeline, which applies Resize([224, 224]).
2. Convert uint8 pixels to float32.
3. Scale [0, 255] to [0, 1] by division by 255.
4. Scale [0, 1] to [-1, 1] using x * 2 - 1. This normalization is the explicitly approved project choice; it is not asserted as unambiguously specified by the 2024 paper.
5. Reorder HWC to CHW, make contiguous, and add a batch dimension.

Default output: CPU torch.float32 tensor shaped [1, 3, 224, 224], RGB channel order, values in [-1, 1]. The requested size is configurable as a positive integer or (height, width) pair. Direct resize does not preserve aspect ratio; non-square images are geometrically resized to the target dimensions.

## Stage 3: multiscale image encoder
Interface:
- ImageEncoder().forward(image_batch) -> (block3, block4, block5, block6)
- encode_image(image_batch) -> same tuple, using a freshly initialized encoder.

Input contract: float32 NCHW RGB tensor, normally the Stage 2 output. The encoder accepts batches and spatial sizes of at least 32 x 32.

Paper-confirmed architecture (Nguyen et al., 2024, Section III-A, Figure 2):
- Six VGG-like blocks.
- Output channel widths: 16, 32, 64, 128, 256, 512.
- All convolution kernels are 3 x 3.
- Feature maps from the third block onward are retained for later feature fusion.
- The paper describes feature-map decimation beginning at the second block; its prose does not fully specify each layer's stride/pooling operation.

Explicit reference-guided project choices, not fully specified by the paper:
- Convolutions per block: 2, 3, 3, 3, 3, 4.
- Each convolution is followed by BatchNorm2d and ReLU.
- The first convolution of blocks 2–6 uses stride 2; all other convolutions use stride 1.
- No max-pooling is used.
- Convolution weights use Kaiming normal initialization; BatchNorm scales/biases initialize to 1/0.

With the default 224 x 224 Stage 2 input, the retained native-resolution features are:
- block 3: [B, 64, 56, 56]
- block 4: [B, 128, 28, 28]
- block 5: [B, 256, 14, 14]
- block 6: [B, 512, 7, 7]

The encoder returns these four tensors as an ordered tuple. It does not resize or concatenate them and does not implement point-cloud processing or feature fusion.

## Stage boundaries
Stage 3 ends at the four native-resolution image feature maps. Point-cloud input/encoding, projection, feature fusion, AdaIN, embeddings, and all later modules remain out of scope.
