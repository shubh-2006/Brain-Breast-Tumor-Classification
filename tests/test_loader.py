from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import tensorflow as tf

from backend.config import (
    CLASSES,
    IMG_SIZE,
    LEGACY_MODEL_REGISTRY as MODEL_REGISTRY
)
from backend.models import loader
from backend.models.loader import TrigConv2D


@pytest.fixture
def artifacts_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "ARTIFACTS_DIR", tmp_path)

    return tmp_path


@pytest.fixture
def mock_hub(monkeypatch, tmp_path):
    download = Mock(
        return_value=str(tmp_path / "downloaded.keras")
    )

    monkeypatch.setattr(loader, "hf_hub_download", download)

    return download


@pytest.mark.parametrize("source", ["auto", "local"])
def test_local_model(artifacts_dir, mock_hub, source):
    path = artifacts_dir / MODEL_REGISTRY["trig"].filename
    path.touch()

    result = loader.resolve_model_path("trig", source)

    assert result == str(path)
    mock_hub.assert_not_called()


def test_hub_fallback(artifacts_dir, mock_hub):
    result = loader.resolve_model_path("trig", "auto")

    assert result == mock_hub.return_value

    mock_hub.assert_called_once_with(
        repo_id=loader.HF_REPO_ID,
        filename=MODEL_REGISTRY["trig"].filename
    )


def test_explicit_hub_source(artifacts_dir, mock_hub):
    path = artifacts_dir / MODEL_REGISTRY["trig"].filename
    path.touch()

    result = loader.resolve_model_path("trig", "hub")

    assert result == mock_hub.return_value

    mock_hub.assert_called_once_with(
        repo_id=loader.HF_REPO_ID,
        filename=MODEL_REGISTRY["trig"].filename
    )


def test_missing_local_model(artifacts_dir, mock_hub):
    with pytest.raises(FileNotFoundError):
        loader.resolve_model_path("trig", "local")

    mock_hub.assert_not_called()


def test_unknown_model(mock_hub):
    with pytest.raises(ValueError, match="Unknown model"):
        loader.resolve_model_path("unknown")

    mock_hub.assert_not_called()


def test_invalid_source(mock_hub):
    with pytest.raises(ValueError, match="Source must be"):
        loader.resolve_model_path("trig", "invalid")

    mock_hub.assert_not_called()


@pytest.mark.parametrize(
    "model_id",
    ["baseline", "resnet50", "trig"]
)
def test_model_loading(monkeypatch, model_id):
    model = SimpleNamespace(
        inputs=[
            SimpleNamespace(
                shape=(None, IMG_SIZE, IMG_SIZE, 3)
            )
        ],
        outputs=[
            SimpleNamespace(
                shape=(None, len(CLASSES))
            )
        ]
    )

    resolve = Mock(return_value="model.keras")
    keras_load = Mock(return_value=model)

    monkeypatch.setattr(
        loader,
        "resolve_model_path",
        resolve
    )

    monkeypatch.setattr(
        loader.tf.keras.models,
        "load_model",
        keras_load
    )

    result = loader.load_model(model_id, source="local")

    assert result is model

    resolve.assert_called_once_with(model_id, "local")

    custom_objects = {}

    if model_id == "trig":
        custom_objects = {
            "TrigConv2D": TrigConv2D,
            "OncoScan>TrigConv2D": TrigConv2D
        }

    keras_load.assert_called_once_with(
        "model.keras",
        custom_objects=custom_objects,
        compile=False,
        safe_mode=True
    )


@pytest.mark.parametrize(
    "input_shapes, output_shapes, message",
    [
        (
            [
                (None, IMG_SIZE, IMG_SIZE, 3),
                (None, IMG_SIZE, IMG_SIZE, 3)
            ],
            [(None, len(CLASSES))],
            "Unexpected model structure"
        ),
        (
            [(None, IMG_SIZE, IMG_SIZE, 3)],
            [
                (None, len(CLASSES)),
                (None, len(CLASSES))
            ],
            "Unexpected model structure"
        ),
        (
            [(None, 64, 64, 3)],
            [(None, len(CLASSES))],
            "Unexpected model input shape"
        ),
        (
            [(None, IMG_SIZE, IMG_SIZE, 3)],
            [(None, len(CLASSES) + 1)],
            "Unexpected number of output classes"
        )
    ]
)
def test_model_validation(
    monkeypatch,
    input_shapes,
    output_shapes,
    message
):
    model = SimpleNamespace(
        inputs=[
            SimpleNamespace(shape=shape)
            for shape in input_shapes
        ],
        outputs=[
            SimpleNamespace(shape=shape)
            for shape in output_shapes
        ]
    )

    monkeypatch.setattr(
        loader,
        "resolve_model_path",
        Mock(return_value="model.keras")
    )

    monkeypatch.setattr(
        loader.tf.keras.models,
        "load_model",
        Mock(return_value=model)
    )

    with pytest.raises(ValueError, match=message):
        loader.load_model("trig")


def test_trigonometric_filters():
    layer = TrigConv2D(
        filters=2,
        kernel_size=3,
        frequency=1.0
    )

    image = np.zeros((1, 5, 5, 3), dtype=np.float32)
    image[0, 2, 2, :] = 1.0

    result = layer(tf.convert_to_tensor(image)).numpy()

    assert result.shape == (1, 5, 5, 2)
    assert np.isfinite(result).all()
    assert len(layer.trainable_weights) == 0

    np.testing.assert_allclose(
        result[0, 2, 2, :],
        [0.0, 3.0],
        atol=1e-6
    )

    config = layer.get_config()

    assert config["filters"] == 2
    assert config["kernel_size"] == 3
    assert config["frequency"] == 1.0


@pytest.mark.parametrize("model_id", ["baseline", "trig"])
def test_model_serialization(artifacts_dir, mock_hub, model_id):
    inputs = tf.keras.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    if model_id == "trig":
        features = TrigConv2D(
            filters=4,
            kernel_size=3,
            frequency=1.0
        )(inputs)
    else:
        features = tf.keras.layers.Conv2D(
            filters=4,
            kernel_size=3,
            padding="same",
            activation="relu"
        )(inputs)

    features = tf.keras.layers.GlobalAveragePooling2D()(
        features
    )

    outputs = tf.keras.layers.Dense(
        len(CLASSES),
        activation="softmax"
    )(features)

    model = tf.keras.Model(inputs, outputs)

    image = np.random.default_rng(42).random(
        (1, IMG_SIZE, IMG_SIZE, 3),
        dtype=np.float32
    )

    expected = model(image, training=False).numpy()

    path = artifacts_dir / MODEL_REGISTRY[model_id].filename

    model.save(path)

    restored = loader.load_model(model_id, source="local")

    actual = restored(image, training=False).numpy()

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6
    )

    mock_hub.assert_not_called()

    if model_id == "trig":
        assert any(
            isinstance(layer, TrigConv2D)
            for layer in restored.layers
        )
