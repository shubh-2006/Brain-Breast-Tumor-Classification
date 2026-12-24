
import numpy as np
import pytest
import tensorflow as tf

from backend.utils.gradcam import (
    find_last_conv_layer,
    get_gradcam_heatmap,
    generate_gradcam,
    overlay_gradcam
)


@pytest.fixture
def small_cnn():
    inputs = tf.keras.Input(shape=(8, 8, 3))

    conv = tf.keras.layers.Conv2D(
        filters=2,
        kernel_size=1,
        activation="relu",
        use_bias=False,
        name="feature_map"
    )

    features = conv(inputs)

    pooled = tf.keras.layers.GlobalAveragePooling2D()(
        features
    )

    classifier = tf.keras.layers.Dense(
        units=2,
        activation="softmax",
        use_bias=False
    )

    outputs = classifier(pooled)

    model = tf.keras.Model(inputs, outputs)

    kernels = np.zeros(
        (1, 1, 3, 2),
        dtype=np.float32
    )

    kernels[0, 0, 0, 0] = 1.0
    kernels[0, 0, 1, 1] = 1.0

    conv.set_weights([kernels])

    classifier.set_weights([
        np.eye(2, dtype=np.float32)
    ])

    return model


@pytest.fixture
def input_tensor():
    image = np.zeros(
        (1, 8, 8, 3),
        dtype=np.float32
    )

    image[0, :, :4, 0] = 1.0
    image[0, :, 4:, 1] = 0.5

    return image


def test_find_last_conv_layer(small_cnn):
    assert find_last_conv_layer(
        small_cnn
    ) == "feature_map"


def test_preferred_resnet_layer():
    inputs = tf.keras.Input(shape=(8, 8, 3))

    x = tf.keras.layers.Conv2D(
        2,
        1,
        name="conv5_block3_out"
    )(inputs)

    x = tf.keras.layers.Conv2D(
        2,
        1,
        name="later_conv"
    )(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    outputs = tf.keras.layers.Dense(
        2,
        activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    assert find_last_conv_layer(
        model
    ) == "conv5_block3_out"


def test_model_without_conv_layers():
    inputs = tf.keras.Input(shape=(4,))
    outputs = tf.keras.layers.Dense(2)(inputs)

    model = tf.keras.Model(inputs, outputs)

    with pytest.raises(
        ValueError,
        match="No suitable convolutional layer"
    ):
        find_last_conv_layer(model)


def test_automatic_target_class(small_cnn, input_tensor):
    automatic = get_gradcam_heatmap(
        small_cnn,
        input_tensor
    )

    explicit = get_gradcam_heatmap(
        small_cnn,
        input_tensor,
        pred_index=0
    )

    np.testing.assert_allclose(
        automatic,
        explicit,
        atol=1e-6
    )


@pytest.mark.parametrize("class_index", [0, 1])
def test_class_specific_heatmap(
    small_cnn,
    input_tensor,
    class_index
):
    heatmap = get_gradcam_heatmap(
        small_cnn,
        input_tensor,
        pred_index=class_index
    )

    expected = np.zeros(
        (8, 8),
        dtype=np.float32
    )

    if class_index == 0:
        expected[:, :4] = 1.0
    else:
        expected[:, 4:] = 1.0

    assert heatmap.shape == (8, 8)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0
    assert heatmap.max() <= 1

    np.testing.assert_allclose(
        heatmap,
        expected,
        atol=1e-6
    )


def test_zero_activation_heatmap(small_cnn, input_tensor):
    input_tensor.fill(0)

    heatmap = get_gradcam_heatmap(
        small_cnn,
        input_tensor,
        pred_index=0
    )

    assert np.isfinite(heatmap).all()
    assert np.all(heatmap == 0)


@pytest.mark.parametrize("class_index", [-1, 2])
def test_invalid_target_class(
    small_cnn,
    input_tensor,
    class_index
):
    with pytest.raises(
        ValueError,
        match="Invalid target class index"
    ):
        get_gradcam_heatmap(
            small_cnn,
            input_tensor,
            pred_index=class_index
        )


def test_gradcam_requires_dense_output(input_tensor):
    inputs = tf.keras.Input(shape=(8, 8, 3))

    x = tf.keras.layers.Conv2D(2, 1)(inputs)

    outputs = tf.keras.layers.GlobalAveragePooling2D()(x)

    model = tf.keras.Model(inputs, outputs)

    with pytest.raises(
        ValueError,
        match="Expected a Dense classification layer"
    ):
        get_gradcam_heatmap(model, input_tensor)


def test_zero_heatmap_overlay():
    original = np.full(
        (48, 64, 3),
        100,
        dtype=np.uint8
    )

    heatmap = np.zeros((4, 4), dtype=np.float32)

    overlay = overlay_gradcam(original, heatmap)

    np.testing.assert_array_equal(
        overlay,
        original
    )


def test_positive_heatmap_overlay():
    original = np.zeros(
        (48, 64, 3),
        dtype=np.uint8
    )

    heatmap = np.ones((4, 4), dtype=np.float32)

    overlay = overlay_gradcam(original, heatmap)

    assert overlay.shape == original.shape
    assert overlay.dtype == np.uint8
    assert np.any(overlay != original)
    assert np.all(original == 0)


def test_zero_overlay_opacity():
    original = np.full(
        (48, 64, 3),
        100,
        dtype=np.uint8
    )

    heatmap = np.ones((4, 4), dtype=np.float32)

    overlay = overlay_gradcam(
        original,
        heatmap,
        alpha=0.0
    )

    np.testing.assert_array_equal(
        overlay,
        original
    )


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_invalid_overlay_opacity(alpha):
    original = np.zeros(
        (48, 64, 3),
        dtype=np.uint8
    )

    heatmap = np.ones((4, 4), dtype=np.float32)

    with pytest.raises(
        ValueError,
        match="Alpha must be between 0 and 1"
    ):
        overlay_gradcam(
            original,
            heatmap,
            alpha=alpha
        )


def test_overlay_resolution_limit():
    original = np.zeros(
        (1200, 600, 3),
        dtype=np.uint8
    )

    heatmap = np.ones((4, 4), dtype=np.float32)

    overlay = overlay_gradcam(original, heatmap)

    assert overlay.shape == (1024, 512, 3)
    assert overlay.dtype == np.uint8


def test_frozen_nested_backbone(input_tensor):

    backbone_inputs = tf.keras.Input(shape=(8, 8, 3))
    conv = tf.keras.layers.Conv2D(
        2, 1, activation="relu", use_bias=False,
        name="conv5_block3_out"
    )
    backbone = tf.keras.Model(
        backbone_inputs,
        conv(backbone_inputs),
        name="resnet50"
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(8, 8, 3))
    x = tf.keras.layers.Activation(
        "linear",
        name="imagenet_preprocessing"
    )(inputs)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    classifier = tf.keras.layers.Dense(
        2, activation="softmax", use_bias=False
    )
    model = tf.keras.Model(inputs, classifier(x))

    kernels = np.zeros((1, 1, 3, 2), dtype=np.float32)
    kernels[0, 0, 0, 0] = 1.0
    kernels[0, 0, 1, 1] = 1.0

    conv.set_weights([kernels])
    classifier.set_weights([np.eye(2, dtype=np.float32)])

    heatmap, reconstructed, index = generate_gradcam(
        model,
        input_tensor
    )

    original = model(input_tensor, training=False).numpy()
    np.testing.assert_allclose(reconstructed, original, atol=1e-6)

    expected = np.zeros((8, 8), dtype=np.float32)
    expected[:, :4] = 1.0

    np.testing.assert_allclose(heatmap, expected, atol=1e-6)
    assert index == 0
    assert find_last_conv_layer(model) == "conv5_block3_out"
