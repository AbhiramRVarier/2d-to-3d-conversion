"""Stage 4: random initial 3-D point cloud generation.

The paper specifies 250 initial points for the upsampling GraphX variant and
requires their projections under fixed camera intrinsics to cover the image
plane. It does not specify the sampling distribution or camera parameters.
This module uses an explicit, configurable pinhole-camera assumption.
"""
from __future__ import annotations

from collections.abc import Sequence
import torch

ImageSize = int | tuple[int, int]


class RandomPointCloudGenerator:
    """Generate reproducible random XYZ points in camera coordinates.

    Projected pixels are sampled uniformly over the image rectangle. Positive
    depth is sampled uniformly from depth_range, then unprojected with a 3x3
    camera intrinsic matrix. If omitted, a centered pinhole camera is assumed:
    fx=fy=max(height,width), cx=(width-1)/2, cy=(height-1)/2.

    The default camera and depth range are project assumptions, not paper facts.
    Output is a CPU float32 tensor with shape [N,3], ordered as (x,y,z).
    """

    def __init__(self, num_points: int = 250, seed: int | None = None,
                 depth_range: tuple[float, float] = (1.0, 2.0)) -> None:
        if isinstance(num_points, bool) or not isinstance(num_points, int):
            raise TypeError("num_points must be an integer")
        if num_points <= 0:
            raise ValueError("num_points must be positive")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("seed must be an integer or None")
        if (not isinstance(depth_range, Sequence)
                or isinstance(depth_range, (str, bytes)) or len(depth_range) != 2):
            raise TypeError("depth_range must be a (minimum, maximum) pair")
        near, far = depth_range
        if not isinstance(near, (int, float)) or not isinstance(far, (int, float)):
            raise TypeError("depth_range values must be numeric")
        if not (0.0 < float(near) <= float(far)):
            raise ValueError("depth_range must satisfy 0 < near <= far")
        self.num_points = num_points
        self.seed = seed
        self.depth_range = (float(near), float(far))
        self._generator = torch.Generator(device="cpu")
        if seed is None:
            self._generator.seed()
        else:
            self._generator.manual_seed(seed)

    @staticmethod
    def _validate_image_size(image_size: ImageSize) -> tuple[int, int]:
        if isinstance(image_size, int) and not isinstance(image_size, bool):
            height = width = image_size
        elif (isinstance(image_size, Sequence)
              and not isinstance(image_size, (str, bytes)) and len(image_size) == 2):
            height, width = image_size
        else:
            raise TypeError("image_size must be a positive int or (height, width)")
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (height, width)):
            raise ValueError("image_size dimensions must be positive integers")
        return height, width

    @staticmethod
    def _camera_matrix(image_size, camera_intrinsics):
        height, width = image_size
        if camera_intrinsics is None:
            focal = float(max(height, width))
            return torch.tensor([[focal, 0.0, (width - 1) / 2.0],
                                 [0.0, focal, (height - 1) / 2.0],
                                 [0.0, 0.0, 1.0]], dtype=torch.float32)
        try:
            matrix = torch.as_tensor(camera_intrinsics, dtype=torch.float32, device="cpu")
        except (TypeError, ValueError, RuntimeError) as exc:
            raise TypeError("camera_intrinsics must be a numeric 3x3 matrix") from exc
        if matrix.shape != (3, 3):
            raise ValueError(f"camera_intrinsics must have shape [3,3]; got {tuple(matrix.shape)}")
        if not torch.isfinite(matrix).all():
            raise ValueError("camera_intrinsics must contain only finite values")
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            raise ValueError("camera focal lengths fx and fy must be positive")
        if not torch.allclose(matrix[2], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6, rtol=0.0):
            raise ValueError("camera_intrinsics must use the standard pinhole last row")
        if abs(float(matrix[0, 1])) > 1e-6 or abs(float(matrix[1, 0])) > 1e-6:
            raise ValueError("skewed camera intrinsics are not supported")
        return matrix

    def generate(self, image_size: ImageSize = 224, camera_intrinsics=None) -> torch.Tensor:
        """Generate [num_points,3] XYZ points projecting across the image plane."""
        height, width = self._validate_image_size(image_size)
        k = self._camera_matrix((height, width), camera_intrinsics)
        u = torch.rand(self.num_points, generator=self._generator) * max(width - 1, 1)
        v = torch.rand(self.num_points, generator=self._generator) * max(height - 1, 1)
        near, far = self.depth_range
        z = near + torch.rand(self.num_points, generator=self._generator) * (far - near)
        x = (u - k[0, 2]) * z / k[0, 0]
        y = (v - k[1, 2]) * z / k[1, 1]
        return torch.stack((x, y, z), dim=1).to(torch.float32).contiguous()


def generate_random_point_cloud(image_size: ImageSize = 224, num_points: int = 250,
                                seed: int | None = None,
                                depth_range: tuple[float, float] = (1.0, 2.0),
                                camera_intrinsics=None) -> torch.Tensor:
    """Convenience function for generating one random initial point cloud."""
    return RandomPointCloudGenerator(num_points, seed, depth_range).generate(
        image_size, camera_intrinsics
    )
