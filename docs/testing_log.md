# Testing Log

## Stage 1
Tests have been authored in `tests/test_image_input.py` and executed in the local working environment before publishing.

Covered cases:
- Valid Pillow RGB image.
- Valid RGB NumPy array.
- Grayscale and RGBA rejection.
- Palette image rejection.
- Wrong array shape/channel count.
- Non-uint8 input rejection.
- Local file loading.
- Grayscale file rejection.
- Missing file.
- Corrupted file.
- Dimension preservation for differing sizes.
- Read-only pixel buffer.
- Convenience loader interface.

The local execution result previously recorded was 16 passed. The GitHub connector cannot execute pytest in the hosted repository; remote CI has not been configured or run.
