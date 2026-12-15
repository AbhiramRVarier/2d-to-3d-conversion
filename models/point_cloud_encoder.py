"""Stage 5: multiscale point-cloud encoder / feature-fusion modules.

Paper basis: Nguyen et al. (2024), Section III-B, Fig. 2(b), Eqs. (1)-(3).

Paper-defined operations:
- project each 3D point onto each image feature map;
- bilinearly sample point-specific image features;
- compute 2D-to-3D AdaIN global features;
- concatenate local and global features;
- apply FC layers to produce the next scale's point features.

Underspecified details are exposed/documented as implementation choices below.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


FEATURE_CHANNELS = (64, 128, 256, 512)


def default_camera_intrinsics(image_size: tuple[int, int], *, device=None,
                              dtype=torch.float32) -> torch.Tensor:
    """Fallback pinhole intrinsics matching Stage 4's documented assumption."""
    height, width = image_size
    focal = float(max(height, width))
    return torch.tensor(
        [[focal, 0.0, (width - 1) / 2.0],
         [0.0, focal, (height - 1) / 2.0],
         [0.0, 0.0, 1.0]],
        device=device, dtype=dtype,
    )


def project_points(
    points: torch.Tensor,
    camera_intrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project camera-frame XYZ points to pixel UV; return UV and validity.

    Points with non-positive depth are marked invalid. UV is not clipped.
    """
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [B,N,3]")
    batch = points.shape[0]
    if camera_intrinsics.ndim == 2:
        camera_intrinsics = camera_intrinsics.unsqueeze(0).expand(batch, -1, -1)
    if camera_intrinsics.shape != (batch, 3, 3):
        raise ValueError("camera_intrinsics must have shape [3,3] or [B,3,3]")

    z = points[..., 2]
    safe_z = torch.where(z.abs() > 1e-8, z, torch.ones_like(z))
    fx = camera_intrinsics[:, 0, 0].unsqueeze(1)
    fy = camera_intrinsics[:, 1, 1].unsqueeze(1)
    cx = camera_intrinsics[:, 0, 2].unsqueeze(1)
    cy = camera_intrinsics[:, 1, 2].unsqueeze(1)
    u = fx * points[..., 0] / safe_z + cx
    v = fy * points[..., 1] / safe_z + cy
    return torch.stack((u, v), dim=-1), z > 1e-8


def bilinear_sample_features(
    feature_map: torch.Tensor,
    pixel_uv: torch.Tensor,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Sample [B,C,Hf,Wf] at full-image pixel coordinates [B,N,2].

    Mapping from image pixels to feature-map pixels uses half-pixel scaling;
    grid_sample performs bilinear interpolation with zero padding.
    """
    if feature_map.ndim != 4:
        raise ValueError("feature_map must have shape [B,C,Hf,Wf]")
    if pixel_uv.ndim != 3 or pixel_uv.shape[-1] != 2:
        raise ValueError("pixel_uv must have shape [B,N,2]")
    batch, _, feature_h, feature_w = feature_map.shape
    if pixel_uv.shape[0] != batch:
        raise ValueError("feature_map and pixel_uv batch sizes must match")
    image_h, image_w = image_size

    # Half-pixel coordinate mapping between image and downsampled feature grid.
    u = (pixel_uv[..., 0] + 0.5) * (feature_w / image_w) - 0.5
    v = (pixel_uv[..., 1] + 0.5) * (feature_h / image_h) - 0.5

    if feature_w > 1:
        grid_x = 2.0 * u / (feature_w - 1) - 1.0
    else:
        grid_x = torch.zeros_like(u)
    if feature_h > 1:
        grid_y = 2.0 * v / (feature_h - 1) - 1.0
    else:
        grid_y = torch.zeros_like(v)
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(2)
    sampled = F.grid_sample(
        feature_map, grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )
    return sampled.squeeze(-1).transpose(1, 2).contiguous()


class EmbeddingModule(nn.Module):
    """One scale's local/global feature fusion and point-feature embedding."""

    def __init__(self, channels: int, next_channels: int) -> None:
        super().__init__()
        self.point_projection = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
        )
        self.fusion = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, next_channels),
            nn.ReLU(inplace=True),
        )
        self.eps = 1e-5

    def forward(
        self,
        point_features: torch.Tensor,
        image_feature: torch.Tensor,
        pixel_uv: torch.Tensor,
        image_size: tuple[int, int],
        valid_depth: torch.Tensor,
    ) -> torch.Tensor:
        local = bilinear_sample_features(image_feature, pixel_uv, image_size)
        local = local * valid_depth.unsqueeze(-1).to(local.dtype)

        point_features = self.point_projection(point_features)
        point_mean = point_features.mean(dim=1, keepdim=True)
        point_std = point_features.var(
            dim=1, keepdim=True, unbiased=False
        ).add(self.eps).sqrt()

        image_mean = image_feature.mean(dim=(2, 3), keepdim=False).unsqueeze(1)
        image_std = image_feature.var(
            dim=(2, 3), keepdim=False, unbiased=False
        ).add(self.eps).sqrt().unsqueeze(1)

        global_feature = (
            (point_features - point_mean) / point_std * image_std + image_mean
        )
        fused = torch.cat((local, global_feature), dim=-1)
        return self.fusion(fused)


class PointCloudEncoder(nn.Module):
    """Encode an initial XYZ point cloud using four image feature scales.

    Args:
        image_features: ordered (block3, block4, block5, block6) tensors.
        point_cloud: camera-frame XYZ tensor [B,N,3].
        camera_intrinsics: [3,3] or [B,3,3]. If omitted, the same fallback
            pinhole intrinsics as Stage 4 are assumed.
        image_size: (height,width) of the image from which feature maps arose.

    Returns:
        Tuple of point features at the four scales:
        [B,N,64], [B,N,128], [B,N,256], [B,N,512].

    FC layer widths/counts, feature-grid coordinate alignment, epsilon and
    out-of-bounds padding are not fully specified in the paper; see docs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.xyz_projection = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.embedding_modules = nn.ModuleList(
            EmbeddingModule(channels, next_channels)
            for channels, next_channels in zip(
                FEATURE_CHANNELS, FEATURE_CHANNELS[1:] + (FEATURE_CHANNELS[-1],)
            )
        )

    @staticmethod
    def _validate(
        point_cloud: torch.Tensor,
        image_features: Sequence[torch.Tensor],
        image_size: tuple[int, int],
    ) -> None:
        if not isinstance(point_cloud, torch.Tensor):
            raise TypeError("point_cloud must be a torch.Tensor")
        if point_cloud.ndim != 3 or point_cloud.shape[-1] != 3:
            raise ValueError("point_cloud must have shape [B,N,3]")
        if point_cloud.shape[0] < 1 or point_cloud.shape[1] < 1:
            raise ValueError("point_cloud batch and point dimensions must be non-empty")
        if point_cloud.dtype != torch.float32:
            raise TypeError("point_cloud must use torch.float32")
        if not torch.isfinite(point_cloud).all():
            raise ValueError("point_cloud contains NaN or infinite values")
        if not isinstance(image_features, (tuple, list)) or len(image_features) != 4:
            raise ValueError("image_features must contain four ordered feature maps")
        if len(image_size) != 2 or min(image_size) <= 0:
            raise ValueError("image_size must be a positive (height,width) pair")
        batch = point_cloud.shape[0]
        for index, (feature, channels) in enumerate(
            zip(image_features, FEATURE_CHANNELS), start=3
        ):
            if not isinstance(feature, torch.Tensor) or feature.ndim != 4:
                raise ValueError(f"block{index} feature must be a 4D tensor")
            if feature.shape[0] != batch or feature.shape[1] != channels:
                raise ValueError(
                    f"block{index} must have shape [B,{channels},H,W] "
                    "with the same batch size as point_cloud"
                )
            if feature.dtype != torch.float32:
                raise TypeError(f"block{index} feature must use torch.float32")
            if feature.device != point_cloud.device:
                raise ValueError("point_cloud and image_features must share a device")
            if not torch.isfinite(feature).all():
                raise ValueError(f"block{index} feature contains non-finite values")

    def forward(
        self,
        point_cloud: torch.Tensor,
        image_features: Sequence[torch.Tensor],
        camera_intrinsics: torch.Tensor | None = None,
        image_size: tuple[int, int] = (224, 224),
    ) -> tuple[torch.Tensor, ...]:
        self._validate(point_cloud, image_features, image_size)
        if camera_intrinsics is None:
            camera_intrinsics = default_camera_intrinsics(
                image_size, device=point_cloud.device, dtype=point_cloud.dtype
            )
        else:
            camera_intrinsics = torch.as_tensor(
                camera_intrinsics, device=point_cloud.device, dtype=point_cloud.dtype
            )
        pixel_uv, valid_depth = project_points(point_cloud, camera_intrinsics)

        point_features = self.xyz_projection(point_cloud)
        outputs: list[torch.Tensor] = []
        for module, image_feature in zip(self.embedding_modules, image_features):
            point_features = module(
                point_features, image_feature, pixel_uv, image_size, valid_depth
            )
            outputs.append(point_features)
        return tuple(outputs)


def encode_point_cloud(
    point_cloud: torch.Tensor,
    image_features: Sequence[torch.Tensor],
    camera_intrinsics: torch.Tensor | None = None,
    image_size: tuple[int, int] = (224, 224),
) -> tuple[torch.Tensor, ...]:
    """Convenience API using a freshly initialized PointCloudEncoder."""
    return PointCloudEncoder()(point_cloud, image_features, camera_intrinsics, image_size)
