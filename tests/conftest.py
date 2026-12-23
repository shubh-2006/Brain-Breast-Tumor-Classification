
from io import BytesIO

import pytest
from PIL import Image


@pytest.fixture
def sample_image():
    return Image.new("RGB", (64, 48), (200, 100, 50))


@pytest.fixture
def png_bytes(sample_image):
    buffer = BytesIO()
    sample_image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def jpeg_bytes(sample_image):
    buffer = BytesIO()
    sample_image.save(buffer, format="JPEG")
    return buffer.getvalue()
