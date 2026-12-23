
from io import BytesIO

import numpy as np
import pytest

from PIL import Image

from backend.config import IMG_SIZE
from backend.utils import preprocess

from backend.utils.preprocess import (
    decode_image,
    prepare_input,
    preprocess_image,
    InvalidImageError,
    UnsupportedImageError,
    ImageTooLargeError
)


def test_decode_png(png_bytes):
    image = decode_image(png_bytes)

    assert image.shape == (48, 64, 3)
    assert image.dtype == np.uint8

    np.testing.assert_array_equal(
        image[0, 0],
        [50, 100, 200]
    )


def test_decode_jpeg(jpeg_bytes):
    image = decode_image(jpeg_bytes)

    assert image.shape == (48, 64, 3)
    assert image.dtype == np.uint8


def test_decode_file_object(png_bytes):
    stream = BytesIO(png_bytes)
    stream.seek(5)

    image = decode_image(stream)

    assert image.shape == (48, 64, 3)


@pytest.mark.parametrize("data", [
    b"",
    b"invalid image content"
])
def test_invalid_image(data):
    with pytest.raises(InvalidImageError):
        decode_image(data)


def test_unsupported_format(sample_image):
    buffer = BytesIO()
    sample_image.save(buffer, format="BMP")

    with pytest.raises(UnsupportedImageError):
        decode_image(buffer.getvalue())


def test_upload_size_limit(png_bytes, monkeypatch):
    monkeypatch.setattr(
        preprocess,
        "MAX_UPLOAD_BYTES",
        10
    )

    with pytest.raises(ImageTooLargeError):
        decode_image(png_bytes)


def test_image_pixel_limit(png_bytes, monkeypatch):
    monkeypatch.setattr(
        preprocess,
        "MAX_IMAGE_PIXELS",
        100
    )

    with pytest.raises(ImageTooLargeError):
        decode_image(png_bytes)


def test_multiframe_image(sample_image):
    buffer = BytesIO()

    second_frame = Image.new(
        "RGB",
        sample_image.size,
        (50, 100, 200)
    )

    sample_image.save(
        buffer,
        format="PNG",
        save_all=True,
        append_images=[second_frame],
        duration=100,
        loop=0
    )

    with pytest.raises(UnsupportedImageError):
        decode_image(buffer.getvalue())


@pytest.mark.parametrize("model_id, expected_color", [
    ("baseline", [50, 100, 200]),
    ("resnet50", [50, 100, 200]),
    ("trig", [200, 100, 50])
])
def test_prepare_input(png_bytes, model_id, expected_color):
    original = decode_image(png_bytes)
    tensor = prepare_input(original, model_id)

    assert tensor.shape == (1, IMG_SIZE, IMG_SIZE, 3)
    assert tensor.dtype == np.float32
    assert tensor.min() >= 0
    assert tensor.max() <= 1

    np.testing.assert_allclose(
        tensor[0, 0, 0],
        np.array(expected_color) / 255.0,
        atol=1e-6
    )


def test_unknown_model(png_bytes):
    image = decode_image(png_bytes)

    with pytest.raises(ValueError, match="Unknown model"):
        prepare_input(image, "unknown")


def test_preprocessing_pipeline(png_bytes):
    tensor = preprocess_image(png_bytes, "trig")

    assert tensor.shape == (1, IMG_SIZE, IMG_SIZE, 3)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()
