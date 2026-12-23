
from unittest.mock import Mock

import numpy as np
import pytest

from backend.config import CLASSES, IMG_SIZE
from backend.utils.predict import predict_image


@pytest.fixture
def valid_tensor():
    return np.full(
        (1, IMG_SIZE, IMG_SIZE, 3),
        0.5,
        dtype=np.float32
    )


@pytest.fixture
def model():
    return Mock(
        return_value=np.array([
            [0.05, 0.10, 0.15, 0.65, 0.05]
        ])
    )


def test_prediction_output(model, valid_tensor):
    label, confidence, probabilities = predict_image(
        model,
        valid_tensor
    )

    assert label == "Malignant"
    assert confidence == pytest.approx(0.65)
    assert list(probabilities) == list(CLASSES)
    assert sum(probabilities.values()) == pytest.approx(1.0)

    assert probabilities == pytest.approx({
        "No Tumor": 0.05,
        "Tumor": 0.10,
        "Benign": 0.15,
        "Malignant": 0.65,
        "Normal": 0.05
    })

    model.assert_called_once()

    args, kwargs = model.call_args

    assert args[0].dtype == np.float32
    assert kwargs["training"] is False


@pytest.mark.parametrize("shape", [
    (IMG_SIZE, IMG_SIZE, 3),
    (1, IMG_SIZE, IMG_SIZE, 1),
    (2, IMG_SIZE, IMG_SIZE, 3)
])
def test_invalid_input_shape(model, shape):
    tensor = np.zeros(shape, dtype=np.float32)

    with pytest.raises(ValueError, match="Expected input shape"):
        predict_image(model, tensor)

    model.assert_not_called()


@pytest.mark.parametrize("value", [
    np.nan,
    np.inf,
    -np.inf
])
def test_nonfinite_input(model, valid_tensor, value):
    valid_tensor[0, 0, 0, 0] = value

    with pytest.raises(ValueError, match="invalid pixel values"):
        predict_image(model, valid_tensor)

    model.assert_not_called()


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_input_outside_normalized_range(model, valid_tensor, value):
    valid_tensor[0, 0, 0, 0] = value

    with pytest.raises(ValueError, match="normalized"):
        predict_image(model, valid_tensor)

    model.assert_not_called()


@pytest.mark.parametrize("shape", [
    (len(CLASSES),),
    (1, len(CLASSES) - 1),
    (2, len(CLASSES))
])
def test_invalid_prediction_shape(model, valid_tensor, shape):
    model.return_value = np.zeros(shape)

    with pytest.raises(
        ValueError,
        match="Unexpected prediction shape"
    ):
        predict_image(model, valid_tensor)


@pytest.mark.parametrize("value", [
    np.nan,
    np.inf,
    -np.inf
])
def test_nonfinite_prediction(model, valid_tensor, value):
    model.return_value[0, 0] = value

    with pytest.raises(
        ValueError,
        match="invalid predictions"
    ):
        predict_image(model, valid_tensor)


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_invalid_probability(model, valid_tensor, value):
    model.return_value[0, 0] = value

    with pytest.raises(
        ValueError,
        match="Invalid probability values"
    ):
        predict_image(model, valid_tensor)


def test_probability_sum(model, valid_tensor):
    model.return_value = np.full(
        (1, len(CLASSES)),
        0.1
    )

    with pytest.raises(
        ValueError,
        match="probabilities must sum to 1"
    ):
        predict_image(model, valid_tensor)
