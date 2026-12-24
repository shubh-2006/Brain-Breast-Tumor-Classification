
import numpy as np

from backend.utils.calibration import temperature_scale
from backend.config import CLASSES, IMG_SIZE


def predict_image(model, img, *, temperature=None):

    img = np.asarray(img, dtype=np.float32)

    # Validate input dimensions
    expected_shape = (1, IMG_SIZE, IMG_SIZE, 3)

    if img.shape != expected_shape:
        raise ValueError(
            f"Expected input shape {expected_shape}, "
            f"received {img.shape}"
        )

    # Validate input pixel values
    if not np.isfinite(img).all():
        raise ValueError("Image contains invalid pixel values.")

    if img.min() < 0 or img.max() > 1:
        raise ValueError("Image must be normalized between 0 and 1.")

    # Perform inference
    predictions = model(img, training=False)

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    # Validate model output
    if predictions.shape != (1, len(CLASSES)):
        raise ValueError("Unexpected prediction shape.")

    if not np.isfinite(predictions).all():
        raise ValueError("Model returned invalid predictions.")

    probabilities = predictions[0]

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Invalid probability values.")

    if not np.isclose(probabilities.sum(), 1.0, atol=1e-4):
        raise ValueError("Model probabilities must sum to 1.")

    if temperature is not None:
        probabilities = temperature_scale(
            probabilities,
            temperature
        )

    # Identify the highest-scoring class
    predicted_index = int(np.argmax(probabilities))

    label = CLASSES[predicted_index]

    confidence = float(probabilities[predicted_index])

    # Map every class to its prediction probability
    all_probs = {
        class_name: float(probabilities[i])
        for i, class_name in enumerate(CLASSES)
    }

    return label, confidence, all_probs
