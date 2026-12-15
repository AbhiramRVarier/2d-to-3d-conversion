from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from models.image_input import ImageInput, RGBImage, load_rgb_image


@pytest.fixture
def loader():
    return ImageInput()


def test_valid_rgb_pillow_image(loader):
    image = Image.new("RGB", (23, 17), (10, 20, 30))
    result = loader.load(image)
    assert isinstance(result, RGBImage)
    assert result.shape == (17, 23, 3)
    assert result.dtype == np.uint8
    assert result.pixels[0, 0].tolist() == [10, 20, 30]


def test_valid_rgb_numpy_array(loader):
    array = np.zeros((11, 19, 3), dtype=np.uint8)
    array[0, 0] = [255, 0, 7]
    result = loader.load(array)
    assert result.shape == (11, 19, 3)
    assert result.pixels[0, 0].tolist() == [255, 0, 7]


@pytest.mark.parametrize("mode", ["L", "1"])
def test_reject_grayscale(loader, mode):
    image = Image.new(mode, (12, 8))
    with pytest.raises(ValueError, match="Expected an RGB image"):
        loader.load(image)


def test_reject_rgba(loader):
    image = Image.new("RGBA", (12, 8), (10, 20, 30, 40))
    with pytest.raises(ValueError, match="mode 'RGBA'"):
        loader.load(image)


def test_reject_palette_image(loader):
    image = Image.new("P", (12, 8))
    with pytest.raises(ValueError, match="mode 'P'"):
        loader.load(image)


def test_reject_invalid_array_shape(loader):
    with pytest.raises(ValueError, match="shape"):
        loader.load(np.zeros((10, 10), dtype=np.uint8))


def test_reject_wrong_channel_count(loader):
    with pytest.raises(ValueError, match="shape"):
        loader.load(np.zeros((10, 10, 4), dtype=np.uint8))


def test_reject_non_uint8_array(loader):
    with pytest.raises(TypeError, match="Expected uint8 RGB array"):
        loader.load(np.zeros((10, 10, 3), dtype=np.float32))


def test_load_rgb_file(loader, tmp_path):
    path = tmp_path / "rgb.png"
    Image.new("RGB", (31, 13), (1, 2, 3)).save(path)
    result = loader.load_file(path)
    assert result.shape == (13, 31, 3)
    assert result.pixels[0, 0].tolist() == [1, 2, 3]


def test_reject_grayscale_file(loader, tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (10, 10)).save(path)
    with pytest.raises(ValueError, match="Expected an RGB image"):
        loader.load_file(path)


def test_missing_file(loader, tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        loader.load_file(tmp_path / "missing.png")


def test_corrupted_file(loader, tmp_path):
    path = tmp_path / "corrupt.png"
    path.write_text("not an image")
    with pytest.raises(ValueError, match="invalid image file"):
        loader.load_file(path)


def test_different_image_dimensions(loader):
    for height, width in [(8, 12), (17, 23), (64, 41)]:
        result = loader.load(np.zeros((height, width, 3), dtype=np.uint8))
        assert result.shape == (height, width, 3)


def test_image_pixels_are_read_only(loader):
    result = loader.load(np.zeros((5, 7, 3), dtype=np.uint8))
    assert not result.pixels.flags.writeable
    with pytest.raises(ValueError):
        result.pixels[0, 0, 0] = 255


def test_convenience_function():
    result = load_rgb_image(np.zeros((6, 9, 3), dtype=np.uint8))
    assert result.shape == (6, 9, 3)
