import pytest
import torch

from models.point_cloud_encoder import (
    PointCloudEncoder,
    bilinear_sample_features,
    default_camera_intrinsics,
    encode_point_cloud,
    project_points,
)


def make_inputs(batch=2, points=250):
    cloud = torch.zeros(batch, points, 3, dtype=torch.float32)
    cloud[..., 2] = 1.5
    features = (
        torch.randn(batch, 64, 56, 56),
        torch.randn(batch, 128, 28, 28),
        torch.randn(batch, 256, 14, 14),
        torch.randn(batch, 512, 7, 7),
    )
    return cloud, features


def test_output_shapes_and_dtype():
    cloud, features = make_inputs()
    outputs = PointCloudEncoder()(cloud, features)
    assert [tuple(x.shape) for x in outputs] == [
        (2, 250, 64), (2, 250, 128), (2, 250, 256), (2, 250, 512)
    ]
    assert all(x.dtype == torch.float32 for x in outputs)


def test_projection_matches_pinhole_equations():
    cloud = torch.tensor([[[1.0, 2.0, 2.0]]])
    k = torch.tensor([[2.0, 0.0, 10.0], [0.0, 4.0, 20.0], [0.0, 0.0, 1.0]])
    uv, valid = project_points(cloud, k)
    assert torch.allclose(uv, torch.tensor([[[11.0, 24.0]]]))
    assert valid.item()


def test_default_intrinsics_match_stage4_assumption():
    k = default_camera_intrinsics((224, 224))
    assert k[0, 0] == 224
    assert k[1, 1] == 224
    assert k[0, 2] == 111.5
    assert k[1, 2] == 111.5


def test_bilinear_sampling_constant_feature():
    feature = torch.full((1, 2, 56, 56), 3.0)
    uv = torch.tensor([[[111.5, 111.5]]])
    sampled = bilinear_sample_features(feature, uv, (224, 224))
    assert torch.allclose(sampled, torch.full((1, 1, 2), 3.0), atol=1e-5)


def test_encoder_supports_gradients():
    cloud, features = make_inputs(batch=1, points=16)
    cloud.requires_grad_()
    outputs = PointCloudEncoder()(cloud, features)
    sum(x.mean() for x in outputs).backward()
    assert cloud.grad is not None
    assert torch.isfinite(cloud.grad).all()


def test_custom_intrinsics_and_non_square_input():
    cloud, _ = make_inputs(batch=1, points=12)
    features = (
        torch.randn(1, 64, 40, 60),
        torch.randn(1, 128, 20, 30),
        torch.randn(1, 256, 10, 15),
        torch.randn(1, 512, 5, 8),
    )
    k = torch.tensor([[80.0, 0.0, 119.5], [0.0, 80.0, 79.5], [0.0, 0.0, 1.0]])
    outputs = PointCloudEncoder()(cloud, features, k, (160, 240))
    assert outputs[-1].shape == (1, 12, 512)


def test_convenience_api():
    cloud, features = make_inputs(batch=1, points=8)
    outputs = encode_point_cloud(cloud, features)
    assert len(outputs) == 4


@pytest.mark.parametrize("bad_cloud", [
    torch.zeros(2, 3), torch.zeros(1, 5, 4), torch.zeros(1, 0, 3)
])
def test_invalid_point_cloud_shapes(bad_cloud):
    features = make_inputs(batch=1, points=5)[1]
    with pytest.raises(ValueError):
        PointCloudEncoder()(bad_cloud.float(), features)


def test_rejects_wrong_feature_channels():
    cloud, features = make_inputs(batch=1, points=5)
    wrong = (torch.randn(1, 32, 56, 56), *features[1:])
    with pytest.raises(ValueError):
        PointCloudEncoder()(cloud, wrong)


def test_rejects_non_finite_point_cloud():
    cloud, features = make_inputs(batch=1, points=5)
    cloud[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        PointCloudEncoder()(cloud, features)


def test_rejects_feature_batch_mismatch():
    cloud, features = make_inputs(batch=2, points=5)
    wrong = (features[0][:1], *features[1:])
    with pytest.raises(ValueError):
        PointCloudEncoder()(cloud, wrong)
