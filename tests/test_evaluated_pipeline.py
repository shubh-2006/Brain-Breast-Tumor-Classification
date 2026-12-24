import numpy as np
import pytest

from unittest.mock import Mock

from backend.models.registry import EVALUATED_REGISTRY
from backend.utils.preprocess import (
    decode_image,
    prepare_evaluated_input
)
from backend.utils.calibration import temperature_scale
from backend.utils.predict import predict_image


@pytest.mark.parametrize(
    "model_id",
    list(EVALUATED_REGISTRY)
)
def test_evaluated_preprocessing(png_bytes, model_id):

    original = decode_image(png_bytes)

    tensor = prepare_evaluated_input(
        original,
        model_id
    )

    assert tensor.shape == (1, 128, 128, 3)
    assert tensor.dtype == np.float32

    assert tensor.min() >= 0
    assert tensor.max() <= 1

    np.testing.assert_allclose(
        tensor[0, 0, 0],
        np.array([200, 100, 50]) / 255.0,
        atol=1e-6
    )


@pytest.mark.parametrize(
    "model_id",
    list(EVALUATED_REGISTRY)
)
def test_model_temperature(model_id):

    original = np.array([
        0.05, 0.10, 0.15, 0.65, 0.05
    ])

    temperature = EVALUATED_REGISTRY[
        model_id
    ].temperature

    calibrated = temperature_scale(
        original,
        temperature
    )

    assert np.isfinite(calibrated).all()
    assert calibrated.sum() == pytest.approx(1.0)

    assert np.argmax(calibrated) == np.argmax(original)

    assert calibrated.max() < original.max()


@pytest.mark.parametrize(
    "temperature",
    [0, -1, np.nan, np.inf]
)
def test_invalid_temperature(temperature):

    with pytest.raises(ValueError):
        temperature_scale(
            [0.2, 0.2, 0.2, 0.2, 0.2],
            temperature
        )


def test_temperature_identity():

    probabilities = np.array([
        0.05, 0.10, 0.15, 0.65, 0.05
    ])

    result = temperature_scale(
        probabilities,
        1.0
    )

    np.testing.assert_allclose(
        result,
        probabilities
    )


def test_calibrated_prediction():

    probabilities = np.array([
        [0.05, 0.10, 0.15, 0.65, 0.05]
    ])

    model = Mock(return_value=probabilities)

    image = np.zeros(
        (1, 128, 128, 3),
        dtype=np.float32
    )

    label, score, scores = predict_image(
        model,
        image,
        temperature=1.5
    )

    assert label == "Malignant"
    assert score < 0.65
    assert score == scores["Malignant"]
    assert sum(scores.values()) == pytest.approx(1.0)