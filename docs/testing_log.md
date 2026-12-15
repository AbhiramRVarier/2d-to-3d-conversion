# Testing Log

## Stage 1
Tests are in tests/test_image_input.py. Previously recorded local result: 16 passed. Coverage includes valid RGB Pillow/NumPy input, grayscale/RGBA/palette rejection, malformed arrays, non-uint8 rejection, local file loading, invalid/missing files, dimension preservation, read-only pixels, and convenience loading.

## Stage 2
Tests are in tests/test_image_preprocessing.py. Previously recorded local execution: 20 passed in 1.60s; compileall completed successfully. Coverage includes output shape/dtype/device/range, black/white scaling, RGB order, resizing, configurable dimensions, invalid inputs, and convenience API. User should verify locally.

## Stage 3
Tests are in tests/test_image_encoder.py. They cover architecture, kernels, output shapes, batch size, non-square dimensions, dtype/device, invalid inputs, non-finite values, and convenience API.
Status: committed but not yet executed in user's local environment or remote GitHub CI.

## Stage 4
Tests are in tests/test_random_point_cloud.py. They cover default count and tensor contract, deterministic seeds, distinct seeds, positive configurable depth, projection bounds and image-plane coverage, supplied camera intrinsics, custom point count/rectangular image size, convenience API, and invalid configuration.
Status: added but not yet executed locally or in remote GitHub CI.

## Stage 5
Tests are in tests/test_point_cloud_encoder.py. Coverage includes output tensor shapes/dtypes, pinhole projection, fallback intrinsics, bilinear sampling, gradient flow, custom intrinsics/non-square feature maps, convenience API, and invalid point-cloud/feature inputs.
Status: committed but not yet executed locally or in remote GitHub CI. The GitHub connector cannot run pytest.
