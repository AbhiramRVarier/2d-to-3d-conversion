# Testing Log

## Stage 1
Tests are in tests/test_image_input.py. The previously recorded local result was 16 passed. Coverage includes valid RGB Pillow/NumPy input, grayscale/RGBA/palette rejection, malformed arrays, non-uint8 rejection, local file loading, invalid/missing files, dimension preservation, read-only pixels, and convenience loading.

The GitHub connector cannot execute pytest in the hosted repository; remote CI has not been configured or run.

## Stage 2
Tests are in tests/test_image_preprocessing.py.

Previously verified in a temporary local test workspace:
- Default output shape [1, 3, 224, 224].
- float32 dtype and CPU device.
- Output range [-1, 1].
- Black maps to -1; white maps to +1; midpoint follows x/255*2-1.
- RGB channel order is retained.
- Non-square inputs resize to configured output dimensions.
- Configurable square and rectangular target sizes.
- Invalid input types and invalid target dimensions are rejected.
- Convenience function returns the expected batched tensor.

Previously recorded local execution: python -m pytest -q -> 20 passed in 1.60s. python -m compileall -q models tests completed successfully. These tests have not yet been run on the user's laptop or as remote GitHub CI.

## Stage 3
Tests are in tests/test_image_encoder.py. They cover six blocks, channel schedule, 3 x 3 kernels, retained output count and shapes for 224 x 224 input, batch-size preservation, non-square inputs, dtype/device preservation, invalid input type/shape/dtype, non-finite values, and the convenience function.

Status: tests committed, but not executed in the user's local environment or remote GitHub CI. Do not treat Stage 3 as verified until the user runs the commands locally and shares the output.
