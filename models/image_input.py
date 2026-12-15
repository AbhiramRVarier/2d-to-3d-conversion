"""Stage 1: strict RGB image loading and validation for PCDNetv2.

No resizing, normalization, channel reordering, or other preprocessing is
performed here. Those operations belong to Stage 2.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, UnidentifiedImageError

ImageSource = Union[str, Path, Image.Image, np.ndarray]


@dataclass(frozen=True)
class RGBImage:
    """Validated RGB pixels as HWC uint8; values remain in [0, 255]."""

    pixels: np.ndarray

    def __post_init__(self) -> None:
        arr = self.pixels
        if not isinstance(arr, np.ndarray):
            raise TypeError("pixels must be a numpy.ndarray")
        if arr.dtype != np.uint8:
            raise TypeError(f"RGB pixels must have dtype uint8; got {arr.dtype}")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                "RGB pixels must have shape [height, width, 3]; "
                f"got {arr.shape}"
            )
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Image height and width must be positive; got {arr.shape[:2]}")
        owned = np.ascontiguousarray(arr).copy()
        owned.setflags(write=False)
        object.__setattr__(self, "pixels", owned)

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.pixels.shape

    @property
    def dtype(self) -> np.dtype:
        return self.pixels.dtype


class ImageInput:
    """Load path/PIL/NumPy input and reject all non-RGB forms.

    Paths and Pillow images must have mode exactly 'RGB'. NumPy inputs must
    be uint8 arrays shaped [H, W, 3], interpreted as RGB (never BGR).
    Grayscale, RGBA, palette, CMYK, float and unsupported input types are
    rejected rather than silently converted.
    """

    def load(self, source: ImageSource) -> RGBImage:
        if isinstance(source, (str, Path)):
            return self.load_file(source)
        if isinstance(source, Image.Image):
            return self.from_pillow(source)
        if isinstance(source, np.ndarray):
            return self.from_array(source)
        raise TypeError(
            "source must be a local path, PIL.Image.Image, or uint8 RGB NumPy array; "
            f"got {type(source).__name__}"
        )

    def load_file(self, path: Union[str, Path]) -> RGBImage:
        file_path = Path(path).expanduser()
        if not file_path.exists():
            raise FileNotFoundError(f"Image file does not exist: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"Image path is not a file: {file_path}")
        try:
            with Image.open(file_path) as image:
                image.load()
                return self.from_pillow(image)
        except UnidentifiedImageError as exc:
            raise ValueError(f"Unsupported or invalid image file: {file_path}") from exc
        except OSError as exc:
            raise ValueError(f"Could not decode image file '{file_path}': {exc}") from exc

    def from_pillow(self, image: Image.Image) -> RGBImage:
        if image.mode != "RGB":
            raise ValueError(
                f"Expected an RGB image (Pillow mode 'RGB'); got mode '{image.mode}'. "
                "No implicit grayscale/RGBA/palette conversion is performed."
            )
        return RGBImage(np.asarray(image, dtype=np.uint8))

    def from_array(self, array: np.ndarray) -> RGBImage:
        if array.dtype != np.uint8:
            raise TypeError(f"Expected uint8 RGB array; got dtype {array.dtype}")
        return RGBImage(array)


def load_rgb_image(source: ImageSource) -> RGBImage:
    """Convenience entry point for downstream preprocessing."""
    return ImageInput().load(source)
