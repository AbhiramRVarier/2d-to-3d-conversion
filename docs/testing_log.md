# Testing Log

## Stage 1
Tests are in tests/test_image_input.py. The previously recorded local result was 16 passed. Coverage includes valid RGB Pillow/NumPy input, grayscale/RGBA/palette rejection, malformed arrays, non-uint8 rejection, local file loading, invalid/missing files, dimension preservation, read-only pixels, and convenience loading.

The GitHub connector cannot execute pytest in the hosted repository; remote CI has not been configured or run.

## Stage 2
Tests are in tests/test_image_preprocessing.py.

Verified locally:
- Default output shape [1, 3, 224, 224].
- float32 dtype and CPU device.
- Output range [-1, 1].
- Black maps to -1; white maps to +1; midpoint follows x/255*2-1.
- RGB channel order is retained.
- Non-square inputs resize to configured output dimensions.
- Configurable square and rectangular target sizes.
- Invalid input types and invalid target dimensions are rejected.
- Convenience function returns the expected batched tensor.

Local execution: python -m pytest -q -> 20 passed in 1.60s. python -m compileall -q models tests completed successfully. These tests ran in the model's temporary local test workspace using the repository's Stage 1 input implementation. They have not yet been run on the user's laptop or as remote GitHub CI.
