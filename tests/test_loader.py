from dataclasses import replace
from hashlib import file_digest

import numpy as np
import pytest
import tensorflow as tf

from backend.config import CLASSES, IMG_SIZE
from backend.models import loader
from backend.models.layers import (
    TrigConv2D,
    HarmonicFilterBank,
    ResNetPreprocessing
)
from backend.models.registry import EVALUATED_REGISTRY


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


def test_harmonic_filter_bank():
    layer = HarmonicFilterBank()
    image = np.ones((1, 9, 9, 3), dtype=np.float32)

    result = layer(image).numpy()
    kernel = layer.kernel

    assert kernel.shape == (5, 5, 3, 16)
    assert result.shape == (1, 9, 9, 16)
    assert np.isfinite(result).all()
    assert not layer.trainable_weights

    # Mean-centered, unit-norm filters reject constant interior patches.
    np.testing.assert_allclose(
        kernel.sum(axis=(0, 1, 2)), 0.0, atol=2e-6
    )
    np.testing.assert_allclose(
        np.sqrt(np.square(kernel).sum(axis=(0, 1, 2))),
        1.0, atol=2e-6
    )
    np.testing.assert_allclose(
        result[0, 4, 4], 0.0, atol=2e-6
    )

    image[0, 4, 4, :] += 1.0
    assert np.any(np.abs(layer(image).numpy()[0, 2:7, 2:7]) > 1e-4)


def test_resnet_preprocessing():
    pixel = np.array([[[[1.0, 0.5, 0.0]]]], dtype=np.float32)
    result = ResNetPreprocessing()(pixel).numpy()

    # RGB [0, 1] -> BGR [0, 255] with ImageNet mean subtraction.
    np.testing.assert_allclose(
        result[0, 0, 0],
        [-103.939, 127.5 - 116.779, 255.0 - 123.68],
        atol=1e-4
    )


@pytest.mark.parametrize(
    "model_id",
    ["baseline", "original_trig", "harmonic_spatial", "resnet50"]
)
def test_evaluated_model_serialization(tmp_path, monkeypatch, model_id):
    # Tiny synthetic networks exercise serialization without real checkpoints.
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    if model_id == "original_trig":
        features = TrigConv2D(filters=4, kernel_size=3)(inputs)
    elif model_id == "harmonic_spatial":
        features = HarmonicFilterBank()(inputs)
    elif model_id == "resnet50":
        features = ResNetPreprocessing()(inputs)
    else:
        features = tf.keras.layers.Conv2D(
            4, 3, padding="same", activation="relu"
        )(inputs)

    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(features)
    model = tf.keras.Model(inputs, outputs)

    image = np.random.default_rng(42).random(
        (1, IMG_SIZE, IMG_SIZE, 3),
        dtype=np.float32
    )
    expected = model(image, training=False).numpy()

    directory = tmp_path / "evaluated-v1"
    directory.mkdir()
    spec = EVALUATED_REGISTRY[model_id]
    path = directory / spec.filename
    model.save(path)

    with path.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()

    spec = replace(
        spec,
        size_bytes=path.stat().st_size,
        sha256=checksum,
        parameters=model.count_params()
    )
    monkeypatch.setattr(loader, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(loader, "EVALUATED_REGISTRY", {model_id: spec})

    restored = loader.load_evaluated_model(model_id)
    actual = restored(image, training=False).numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    custom_layer = {
        "original_trig": TrigConv2D,
        "harmonic_spatial": HarmonicFilterBank,
        "resnet50": ResNetPreprocessing
    }.get(model_id)
    if custom_layer:
        assert any(isinstance(layer, custom_layer) for layer in restored.layers)
