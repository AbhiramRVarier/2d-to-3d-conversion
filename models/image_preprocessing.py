"""Stage 2: deterministic RGB image preprocessing for the PCDNetv2 image branch.

The default 224x224 resize follows the inspected PCDNet reference data pipeline.
The [-1, 1] scaling is an explicitly approved reproduction choice; it is not
claimed to be unambiguously specified by the 2024 paper.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image

from models.image_input import RGBImage

ImageSize = int | tuple[int, int]


class ImagePreprocessor:
    """Convert a validated RGBImage to a normalized PyTorch image tensor.

    Input:  RGBImage, HWC, uint8, RGB, [0, 255].
    Output: torch.float32, [1, 3, H, W], RGB, [-1, 1], on CPU.

    By default, images are resized directly to 224x224 with bilinear
    interpolation. This intentionally matches the reference implementation's
    fixed-size resize (rather than preserving aspect ratio).
    """

    def __init__(self, image_size: ImageSize = 224) -> None:
        self.image_size = self._validate_image_size(image_size)

    @staticmethod
    def _validate_image_size(image_size: ImageSize) -> tuple[int, int]:
        if isinstance(image_size, int):
            height = width = image_size
        elif (
            isinstance(image_size, Sequence)
            and not isinstance(image_size, (str, bytes))
            and len(image_size) == 2
        ):
            height, width = image_size
        else:
            raise TypeError("image_size must be a positive int or (height, width) pair")

        if (
            isinstance(height, bool)
            or isinstance(width, bool)
            or not isinstance(height, int)
            or not isinstance(width, int)
        ):
            raise TypeError("image_size dimensions must be integers")
        if height <= 0 or width <= 0:
            raise ValueError("image_size dimensions must be positive")
        return height, width

    def preprocess(self, image: RGBImage) -> torch.Tensor:
        """Preprocess one Stage 1 RGBImage and return a batch of size one."""
        if not isinstance(image, RGBImage):
            raise TypeError(
                "preprocess expects an RGBImage from Stage 1; "
                f"got {type(image).__name__}"
            )

        target_height, target_width = self.image_size
        pil_image = Image.fromarray(image.pixels, mode="RGB")
        resized = pil_image.resize(
            (target_width, target_height),
            resample=Image.Resampling.BILINEAR,
        )

        # uint8 [0,255] -> float32 [0,1] -> float32 [-1,1].
        pixels = np.asarray(resized, dtype=np.uint8).copy()
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        tensor = tensor.to(dtype=torch.float32).div_(255.0).mul_(2.0).sub_(1.0)
        return tensor.unsqueeze(0)


def preprocess_image(
    image: RGBImage, image_size: ImageSize = 224
) -> torch.Tensor:
    """Convenience function for Stage 1 -> Stage 2 preprocessing."""
    return ImagePreprocessor(image_size=image_size).preprocess(image)
