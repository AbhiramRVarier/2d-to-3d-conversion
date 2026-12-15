import pytest
import torch

from models.image_encoder import (
    CHANNELS,
    CONVOLUTIONS_PER_BLOCK,
    ImageEncoder,
    encode_image,
)


@pytest.fixture(scope="module")
def encoder():
    # Evaluation mode makes the tests independent of batch-statistics updates.
    model = ImageEncoder()
    model.eval()
    return model


def test_architecture_has_six_blocks_and_expected_channels(encoder):
    assert len(encoder.blocks) == 6
    assert CHANNELS == (16, 32, 64, 128, 256, 512)
    assert CONVOLUTIONS_PER_BLOCK == (2, 3, 3, 3, 3, 4)


def test_all_convolutions_use_three_by_three_kernels(encoder):
    convolutions = [
        layer for layer in encoder.modules() if isinstance(layer, torch.nn.Conv2d)
    ]
    assert len(convolutions) == sum(CONVOLUTIONS_PER_BLOCK)
    assert all(layer.kernel_size == (3, 3) for layer in convolutions)


def test_returns_only_blocks_three_to_six_at_expected_scales(encoder):
    with torch.no_grad():
        features = encoder(torch.zeros(1, 3, 224, 224))

    assert isinstance(features, tuple)
    assert len(features) == 4
    assert [tuple(feature.shape) for feature in features] == [
        (1, 64, 56, 56),
        (1, 128, 28, 28),
        (1, 256, 14, 14),
        (1, 512, 7, 7),
    ]


@pytest.mark.parametrize(
    "batch_size",
    [1, 2],
)
def test_preserves_batch_size(encoder, batch_size):
    with torch.no_grad():
        features = encoder(torch.randn(batch_size, 3, 224, 224))
    assert all(feature.shape[0] == batch_size for feature in features)


def test_accepts_non_square_spatial_dimensions(encoder):
    with torch.no_grad():
        features = encoder(torch.randn(1, 3, 256, 192))
    assert [tuple(feature.shape[-2:]) for feature in features] == [
        (64, 48),
        (32, 24),
        (16, 12),
        (8, 6),
    ]


def test_features_are_float32_and_remain_on_input_device(encoder):
    image_batch = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        features = encoder(image_batch)
    assert all(feature.dtype == torch.float32 for feature in features)
    assert all(feature.device == image_batch.device for feature in features)


def test_rejects_non_tensor_input(encoder):
    with pytest.raises(TypeError, match="torch.Tensor"):
        encoder([[[]]])


@pytest.mark.parametrize(
    "bad_input",
    [
        torch.randn(3, 224, 224),
        torch.randn(1, 1, 224, 224),
        torch.randn(1, 4, 224, 224),
        torch.randn(1, 3, 16, 224),
        torch.randn(1, 3, 224, 16),
    ],
)
def test_rejects_invalid_shapes(encoder, bad_input):
    with pytest.raises(ValueError):
        encoder(bad_input)


def test_rejects_non_float32_input(encoder):
    with pytest.raises(TypeError, match="float32"):
        encoder(torch.zeros(1, 3, 224, 224, dtype=torch.uint8))


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_rejects_non_finite_input(encoder, bad_value):
    image_batch = torch.zeros(1, 3, 224, 224)
    image_batch[0, 0, 0, 0] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite"):
        encoder(image_batch)


def test_convenience_function_returns_four_features():
    with torch.no_grad():
        features = encode_image(torch.zeros(1, 3, 224, 224))
    assert len(features) == 4
    assert [feature.shape[1] for feature in features] == [64, 128, 256, 512]
