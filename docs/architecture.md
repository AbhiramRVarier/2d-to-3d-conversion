# Architecture — Stage 1

## Scope
Stage 1 accepts a source RGB image and validates it. It stops before resizing, normalization, tensor conversion, or batching.

## Interface
- `ImageInput.load(source) -> RGBImage`
- `ImageInput.load_file(path) -> RGBImage`
- `load_rgb_image(source) -> RGBImage`

`RGBImage.pixels` is an immutable, contiguous NumPy array in HWC layout, RGB channel order, uint8 dtype, and [0, 255] value range. Original spatial dimensions are preserved.

## Accepted inputs
- Local image path whose decoded Pillow mode is exactly RGB.
- Pillow image with mode exactly RGB.
- NumPy array [H, W, 3] with dtype uint8, interpreted as RGB.

## Rejected inputs
Grayscale, RGBA, palette, CMYK, corrupted, missing, float, malformed arrays, and unsupported input types. No implicit color conversion occurs.

## Boundaries
Stage 2 will own resizing, scaling/normalization, CHW conversion, and tensor/batch construction. Their parameters must be verified separately from the paper/source evidence.
