# Architecture — Stages 1 and 2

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

## Stage boundaries
Stage 2 ends at the normalized batched image tensor. It does not implement any encoder layers or Stage 3 feature extraction. Stage 3 remains blocked pending explicit approval of Stage 2.
