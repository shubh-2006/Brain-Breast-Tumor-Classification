
from io import BytesIO

import numpy as np
import pytest

from PIL import Image

from backend.utils import preprocess

from backend.utils.preprocess import (
    decode_image,
    prepare_evaluated_input,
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


def test_unknown_model(png_bytes):
    image = decode_image(png_bytes)
    with pytest.raises(ValueError, match="Unknown model"):
        prepare_evaluated_input(image, "unknown")
