import pytest
import torch
from models.random_point_cloud import RandomPointCloudGenerator, generate_random_point_cloud


def project(points, k):
    return (k[0, 0] * points[:, 0] / points[:, 2] + k[0, 2],
            k[1, 1] * points[:, 1] / points[:, 2] + k[1, 2])


def test_default_contract():
    points = RandomPointCloudGenerator(seed=7).generate()
    assert points.shape == (250, 3)
    assert points.dtype == torch.float32 and points.device.type == "cpu"
    assert torch.isfinite(points).all()


def test_seed_reproducibility_and_variation():
    assert torch.equal(RandomPointCloudGenerator(seed=12).generate(),
                       RandomPointCloudGenerator(seed=12).generate())
    assert not torch.equal(RandomPointCloudGenerator(seed=12).generate(),
                           RandomPointCloudGenerator(seed=13).generate())


def test_positive_configurable_depth():
    points = RandomPointCloudGenerator(seed=9, depth_range=(0.5, 3.0)).generate()
    assert torch.all(points[:, 2] >= 0.5) and torch.all(points[:, 2] <= 3.0)


def test_default_intrinsics_project_points_over_image_plane():
    h, w = 120, 200
    points = RandomPointCloudGenerator(seed=5).generate((h, w))
    f = float(max(h, w))
    k = torch.tensor([[f, 0., (w-1)/2], [0., f, (h-1)/2], [0., 0., 1.]])
    u, v = project(points, k)
    assert torch.all((u >= 0) & (u <= w-1))
    assert torch.all((v >= 0) & (v <= h-1))
    assert u.min() < w * .1 and u.max() > w * .9
    assert v.min() < h * .1 and v.max() > h * .9


def test_custom_intrinsics():
    k = torch.tensor([[100., 0., 111.5], [0., 120., 111.5], [0., 0., 1.]])
    points = RandomPointCloudGenerator(seed=3).generate(224, k)
    u, v = project(points, k)
    assert torch.all((u >= 0) & (u <= 223))
    assert torch.all((v >= 0) & (v <= 223))


def test_custom_count_size_and_helper():
    assert RandomPointCloudGenerator(64, 4).generate((80, 120)).shape == (64, 3)
    assert generate_random_point_cloud((32, 48), 12, 2).shape == (12, 3)


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_invalid_count(count):
    with pytest.raises((TypeError, ValueError)):
        RandomPointCloudGenerator(num_points=count)


@pytest.mark.parametrize("size", [0, -1, (10, 0), (10, -2), (10.5, 20), "224"])
def test_invalid_size(size):
    with pytest.raises((TypeError, ValueError)):
        RandomPointCloudGenerator(seed=1).generate(size)


def test_invalid_depth_range():
    with pytest.raises(ValueError):
        RandomPointCloudGenerator(depth_range=(0, 1))
    with pytest.raises(ValueError):
        RandomPointCloudGenerator(depth_range=(2, 1))


@pytest.mark.parametrize("k", [
    [[1, 2], [3, 4]],
    [[0, 0, 1], [0, 1, 1], [0, 0, 1]],
    [[1, 0, 1], [0, float("nan"), 1], [0, 0, 1]],
    [[1, 0, 1], [0, 1, 1], [0.1, 0, 1]],
])
def test_invalid_intrinsics(k):
    with pytest.raises((TypeError, ValueError)):
        RandomPointCloudGenerator(seed=1).generate(32, k)
