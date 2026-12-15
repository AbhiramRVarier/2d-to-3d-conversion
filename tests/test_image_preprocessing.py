import numpy as np
import pytest
import torch

from models.image_input import ImageInput
from models.image_preprocessing import ImagePreprocessor, preprocess_image


@pytest.fixture
def preprocessor():
    return ImagePreprocessor()


def make_rgb(height=32, width=48, color=(0, 127, 255)):
    array = np.empty((height, width, 3), dtype=np.uint8)
    array[:] = color
    return ImageInput().load(array)


def test_default_output_shape_and_layout(preprocessor):
    output = preprocessor.preprocess(make_rgb())
    assert tuple(output.shape) == (1, 3, 224, 224)


def test_output_dtype_is_float32(preprocessor):
    assert preprocessor.preprocess(make_rgb()).dtype == torch.float32


def test_output_is_on_cpu(preprocessor):
    assert preprocessor.preprocess(make_rgb()).device.type == "cpu"


def test_output_values_are_in_minus_one_to_one(preprocessor):
    output = preprocessor.preprocess(make_rgb())
    assert output.min().item() >= -1.0
    assert output.max().item() <= 1.0


def test_scaling_maps_black_to_minus_one():
    output = ImagePreprocessor(8).preprocess(make_rgb(8, 8, (0, 0, 0)))
    assert torch.equal(output, torch.full((1, 3, 8, 8), -1.0))


def test_scaling_maps_white_to_one():
    output = ImagePreprocessor(8).preprocess(make_rgb(8, 8, (255, 255, 255)))
    assert torch.equal(output, torch.full((1, 3, 8, 8), 1.0))


def test_scaling_maps_midpoint_using_expected_formula():
    output = ImagePreprocessor(8).preprocess(make_rgb(8, 8, (127, 127, 127)))
    expected = (127.0 / 255.0) * 2.0 - 1.0
    assert torch.allclose(output, torch.full_like(output, expected), atol=1e-7)


def test_rgb_channel_order_is_preserved():
    output = ImagePreprocessor(8).preprocess(make_rgb(8, 8, (255, 0, 0)))
    assert torch.all(output[0, 0] == 1.0)
    assert torch.all(output[0, 1] == -1.0)
    assert torch.all(output[0, 2] == -1.0)


def test_resize_handles_non_square_input():
    image = make_rgb(height=19, width=37)
    output = ImagePreprocessor((96, 128)).preprocess(image)
    assert tuple(output.shape) == (1, 3, 96, 128)


def test_configurable_square_size():
    output = ImagePreprocessor(64).preprocess(make_rgb())
    assert tuple(output.shape) == (1, 3, 64, 64)


def test_reject_non_stage1_input(preprocessor):
    with pytest.raises(TypeError, match="expects an RGBImage"):
        preprocessor.preprocess(np.zeros((8, 8, 3), dtype=np.uint8))


@pytest.mark.parametrize("size", [0, -1, (10, 0), (0, 10)])
def test_reject_non_positive_image_size(size):
    with pytest.raises(ValueError, match="positive"):
        ImagePreprocessor(size)


@pytest.mark.parametrize("size", ["224", (224.0, 224), (224,), None])
def test_reject_invalid_image_size_type(size):
    with pytest.raises((TypeError, ValueError)):
        ImagePreprocessor(size)


def test_convenience_function_returns_expected_tensor():
    output = preprocess_image(make_rgb(10, 12), image_size=16)
    assert tuple(output.shape) == (1, 3, 16, 16)
    assert output.dtype == torch.float32
