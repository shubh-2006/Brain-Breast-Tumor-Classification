
import io
import cv2
import numpy as np

from PIL import Image, UnidentifiedImageError

from backend.config import (
    IMG_SIZE,
    LEGACY_MODEL_REGISTRY,
    LEGACY_DEFAULT_MODEL
)

from backend.models.registry import EVALUATED_REGISTRY


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000


class InvalidImageError(ValueError):
    pass


class UnsupportedImageError(InvalidImageError):
    pass


class ImageTooLargeError(InvalidImageError):
    pass


# Validate and decode the uploaded image
def decode_image(uploaded_file):

    if isinstance(uploaded_file, bytes):
        data = uploaded_file
    else:
        uploaded_file.seek(0)
        data = uploaded_file.read(MAX_UPLOAD_BYTES + 1)

    if not data:
        raise InvalidImageError("Empty image uploaded.")

    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageTooLargeError("Maximum upload size is 10 MB.")

    try:
        with Image.open(io.BytesIO(data)) as img:

            if img.format not in ("JPEG", "PNG"):
                raise UnsupportedImageError(
                    "Only JPEG and PNG images are supported."
                )

            width, height = img.size

            if width * height > MAX_IMAGE_PIXELS:
                raise ImageTooLargeError(
                    "Image dimensions are too large."
                )

            if getattr(img, "n_frames", 1) != 1:
                raise UnsupportedImageError(
                    "Multi-frame images are not supported."
                )

            img.verify()

    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(
            "Image dimensions are too large."
        ) from exc

    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError(
            "Invalid or corrupted image."
        ) from exc

    file_bytes = np.frombuffer(data, dtype=np.uint8)

    original_image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if original_image is None:
        raise InvalidImageError("Unable to decode image.")

    return original_image


# Convert a decoded BGR image into a model-ready tensor.
def _prepare_tensor(original_image, color_order):

    img = original_image

    if color_order == "RGB":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = cv2.resize(
        img,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    img = img.astype(np.float32) / 255.0

    return np.expand_dims(img, axis=0)


def prepare_input(original_image, model_id=LEGACY_DEFAULT_MODEL):
    """Legacy preprocessing retained for compatibility tests and old artifacts."""

    if model_id not in LEGACY_MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_id}")

    return _prepare_tensor(
        original_image,
        LEGACY_MODEL_REGISTRY[model_id].color_order
    )


def prepare_evaluated_input(original_image, model_id):
    """Match the evaluated checkpoint's RGB, float32, [0, 1] input contract."""

    if model_id not in EVALUATED_REGISTRY:
        raise ValueError(f"Unknown model: {model_id}")

    return _prepare_tensor(
        original_image,
        EVALUATED_REGISTRY[model_id].color_order
    )


def preprocess_image(uploaded_file, model_id=LEGACY_DEFAULT_MODEL):
    original_image = decode_image(uploaded_file)
    return prepare_input(original_image, model_id)
