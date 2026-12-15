import numpy as np
import pytest
import torch

from app import (
    _display_activation, build_point_cloud_figure, render_feature_channels,
)


def test_display_activation_returns_rgb_image_and_raw_statistics():
    feature = torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]])
    image, details = _display_activation(feature, 0)
    assert image.shape == (2, 2, 3)
    assert image.dtype == np.uint8
    assert image[0, 0, 0] == 0
    assert image[1, 1, 0] == 255
    assert "min: 0.000000" in details
    assert "max: 3.000000" in details
    assert "mean: 1.500000" in details


def test_display_activation_handles_constant_channel():
    image, _ = _display_activation(torch.ones(1, 1, 3, 4), 0)
    assert image.shape == (3, 4, 3)
    assert np.all(image == 0)


def test_display_activation_rejects_out_of_range_channel():
    with pytest.raises(ValueError, match="outside"):
        _display_activation(torch.zeros(1, 2, 4, 4), 2)


def test_render_feature_channels_returns_four_image_detail_pairs():
    features = (
        torch.randn(1, 64, 56, 56), torch.randn(1, 128, 28, 28),
        torch.randn(1, 256, 14, 14), torch.randn(1, 512, 7, 7),
    )
    result = render_feature_channels(features, 1, 2, 3, 4)
    assert len(result) == 8
    assert [result[index].shape for index in (0, 2, 4, 6)] == [
        (56, 56, 3), (28, 28, 3), (14, 14, 3), (7, 7, 3)
    ]


def test_render_feature_channels_handles_missing_features():
    result = render_feature_channels(None)
    assert len(result) == 8
    assert all(result[index] is None for index in (0, 2, 4, 6))


def test_point_cloud_figure_contains_all_xyz_points():
    points = torch.tensor([[0., 0., 1.], [1., 2., 3.], [-1., 1., 2.]])
    figure = build_point_cloud_figure(points)
    assert len(figure.data) == 1
    assert len(figure.data[0].x) == 3
    assert list(figure.data[0].x) == [0., 1., -1.]
    assert list(figure.data[0].y) == [0., 2., 1.]
    assert list(figure.data[0].z) == [1., 3., 2.]


def test_point_cloud_figure_rejects_invalid_shape():
    with pytest.raises(ValueError, match=r"\[N,3\]"):
        build_point_cloud_figure(torch.zeros(10, 2))
