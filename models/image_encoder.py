"""Stage 3: VGG-like multiscale image encoder for PCDNetv2.

Paper-confirmed: six blocks, channels 16/32/64/128/256/512, 3x3
convolution kernels, and feature maps from block 3 onward are retained.

Reference-guided project choices (not fully specified by the 2024 paper):
convolution counts, BatchNorm2d, ReLU, and stride-2 downsampling at the
first convolution of blocks 2-6. These choices produce native-resolution
features at 1/4, 1/8, 1/16, and 1/32 of the input resolution.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


CHANNELS = (16, 32, 64, 128, 256, 512)
CONVOLUTIONS_PER_BLOCK = (2, 3, 3, 3, 3, 4)


def _make_block(
    in_channels: int,
    out_channels: int,
    num_convolutions: int,
    downsample: bool,
) -> nn.Sequential:
    """Build one encoder block using 3x3 Conv-BN-ReLU layers."""
    layers: list[nn.Module] = []
    for layer_index in range(num_convolutions):
        stride = 2 if downsample and layer_index == 0 else 1
        layers.extend(
            [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        in_channels = out_channels
    return nn.Sequential(*layers)


class ImageEncoder(nn.Module):
    """Encode a preprocessed image batch into four native-scale feature maps.

    Input:
        Float32 tensor [B, 3, H, W], normally produced by Stage 2.

    Output:
        Tuple (block3, block4, block5, block6), with channel counts
        (64, 128, 256, 512). For a 224x224 input, spatial sizes are
        (56x56, 28x28, 14x14, 7x7).

    Feature maps are returned at their native resolutions. No interpolation,
    concatenation, point-cloud processing, or later-stage fusion is performed.
    """

    def __init__(self) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = 3
        for index, (out_channels, num_convolutions) in enumerate(
            zip(CHANNELS, CONVOLUTIONS_PER_BLOCK)
        ):
            block = _make_block(
                in_channels=in_channels,
                out_channels=out_channels,
                num_convolutions=num_convolutions,
                downsample=(index > 0),
            )
            blocks.append(block)
            in_channels = out_channels

        self.blocks = nn.ModuleList(blocks)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize convolution and batch-normalization layers for ReLU."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _validate_input(image_batch: torch.Tensor) -> None:
        if not isinstance(image_batch, torch.Tensor):
            raise TypeError(
                "ImageEncoder expects a torch.Tensor; "
                f"got {type(image_batch).__name__}"
            )
        if image_batch.ndim != 4:
            raise ValueError(
                "ImageEncoder expects NCHW input with 4 dimensions; "
                f"got shape {tuple(image_batch.shape)}"
            )
        if image_batch.shape[0] <= 0:
            raise ValueError("Image batch must contain at least one image")
        if image_batch.shape[1] != 3:
            raise ValueError(
                f"ImageEncoder expects 3 RGB channels; got {image_batch.shape[1]}"
            )
        if image_batch.shape[2] < 32 or image_batch.shape[3] < 32:
            raise ValueError("Image height and width must both be at least 32")
        if image_batch.dtype != torch.float32:
            raise TypeError(
                f"ImageEncoder expects torch.float32 input; got {image_batch.dtype}"
            )
        if not torch.isfinite(image_batch).all():
            raise ValueError("ImageEncoder input contains NaN or infinite values")

    def forward(self, image_batch: torch.Tensor) -> tuple[torch.Tensor, ...]:
        self._validate_input(image_batch)

        x = image_batch
        retained_features: list[torch.Tensor] = []
        for block_index, block in enumerate(self.blocks, start=1):
            x = block(x)
            if block_index >= 3:
                retained_features.append(x)

        return tuple(retained_features)


def encode_image(image_batch: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Convenience function using a freshly initialized ImageEncoder."""
    return ImageEncoder()(image_batch)
