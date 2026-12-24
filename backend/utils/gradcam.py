import cv2
import numpy as np
import tensorflow as tf


def _find_resnet_backbone(model):

    for layer in model.layers:

        if isinstance(layer, tf.keras.Model):

            if (
                layer.layers
                and layer.layers[-1].name == "conv5_block3_out"
            ):
                return layer

    return None


def find_last_conv_layer(model):

    for layer in model.layers:

        if layer.name == "conv5_block3_out":
            return layer.name

    if _find_resnet_backbone(model) is not None:
        return "conv5_block3_out"

    conv_types = (
        "Conv2D",
        "TrigConv2D",
        "HarmonicFilterBank",
        "DepthwiseConv2D",
        "SeparableConv2D"
    )

    for layer in reversed(model.layers):

        if layer.__class__.__name__ in conv_types:

            if len(layer.output.shape) == 4:
                return layer.name

    raise ValueError(
        "No suitable convolutional layer found."
    )


def _extract_features(model, image_tensor, layer_name):

    backbone = _find_resnet_backbone(model)

    if (
        backbone is not None
        and layer_name == "conv5_block3_out"
    ):

        preprocessing = model.get_layer(
            "imagenet_preprocessing"
        )

        prefix = tf.keras.Model(
            inputs=model.inputs,
            outputs=preprocessing.output
        )

        prepared = prefix(
            image_tensor,
            training=False
        )

        features = backbone(
            prepared,
            training=False
        )

        split_layer = backbone

    else:

        split_layer = model.get_layer(layer_name)

        extractor = tf.keras.Model(
            inputs=model.inputs,
            outputs=split_layer.output
        )

        features = extractor(
            image_tensor,
            training=False
        )

    if len(features.shape) != 4:
        raise ValueError(
            "Expected four-dimensional spatial features."
        )

    split_index = model.layers.index(split_layer)

    head_layers = model.layers[
        split_index + 1:-1
    ]

    return features, head_layers


def generate_gradcam(
    model,
    img_array,
    layer_name=None,
    pred_index=None
):

    if layer_name is None:
        layer_name = find_last_conv_layer(model)

    classifier = model.layers[-1]

    if not isinstance(
        classifier,
        tf.keras.layers.Dense
    ):
        raise ValueError(
            "Expected a Dense classification layer."
        )

    image_tensor = tf.convert_to_tensor(
        img_array,
        dtype=tf.float32
    )

    if (
        len(image_tensor.shape) != 4
        or image_tensor.shape[0] != 1
    ):
        raise ValueError(
            "Grad-CAM expects a single image batch."
        )

    features, head_layers = _extract_features(
        model,
        image_tensor,
        layer_name
    )

    with tf.GradientTape(
        watch_accessed_variables=False
    ) as tape:

        tape.watch(features)

        x = features

        for layer in head_layers:

            if isinstance(
                layer,
                (
                    tf.keras.layers.BatchNormalization,
                    tf.keras.layers.Dropout
                )
            ):
                x = layer(x, training=False)

            else:
                x = layer(x)

        logits = tf.matmul(
            x,
            classifier.kernel
        )

        if classifier.use_bias:
            logits = logits + classifier.bias

        if pred_index is None:
            pred_index = int(
                tf.argmax(logits[0]).numpy()
            )

        if not 0 <= pred_index < int(logits.shape[-1]):
            raise ValueError(
                "Invalid target class index."
            )

        class_score = tf.reduce_sum(
            logits[:, pred_index]
        )

    gradients = tape.gradient(
        class_score,
        features
    )

    if gradients is None:
        raise RuntimeError(
            "Unable to calculate Grad-CAM gradients."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
        keepdims=True
    )

    heatmap = tf.reduce_sum(
        features * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(
            heatmap,
            axis=(1, 2),
            keepdims=True
        )
    )

    tf.debugging.assert_all_finite(
        heatmap,
        "Grad-CAM contains invalid values."
    )

    probabilities = tf.nn.softmax(
        logits,
        axis=-1
    )

    return (
        heatmap[0].numpy(),
        probabilities.numpy(),
        int(pred_index)
    )


def get_gradcam_heatmap(
    model,
    img_array,
    layer_name=None,
    pred_index=None
):

    heatmap, _, _ = generate_gradcam(
        model,
        img_array,
        layer_name=layer_name,
        pred_index=pred_index
    )

    return heatmap

def test_frozen_nested_backbone(input_tensor):

    backbone_inputs = tf.keras.Input(
        shape=(8, 8, 3)
    )

    conv = tf.keras.layers.Conv2D(
        2,
        1,
        activation="relu",
        use_bias=False,
        name="conv5_block3_out"
    )

    backbone_outputs = conv(backbone_inputs)

    backbone = tf.keras.Model(
        backbone_inputs,
        backbone_outputs,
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
        2,
        activation="softmax",
        use_bias=False
    )

    outputs = classifier(x)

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

    heatmap, reconstructed, index = generate_gradcam(
        model,
        input_tensor
    )

    original = model(
        input_tensor,
        training=False
    ).numpy()

    np.testing.assert_allclose(
        reconstructed,
        original,
        atol=1e-6
    )

    expected = np.zeros(
        (8, 8),
        dtype=np.float32
    )

    expected[:, :4] = 1.0

    np.testing.assert_allclose(
        heatmap,
        expected,
        atol=1e-6
    )

    assert index == 0
    assert find_last_conv_layer(model) == "conv5_block3_out"


# Superimpose heatmap on original image
def overlay_gradcam(original_img, heatmap, alpha=0.45):

    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")

    height, width = original_img.shape[:2]

    # Limit visualization resolution
    if max(height, width) > 1024:

        scale = 1024 / max(height, width)

        original_img = cv2.resize(
            original_img,
            (
                max(1, round(width * scale)),
                max(1, round(height * scale))
            ),
            interpolation=cv2.INTER_AREA
        )

    heatmap = cv2.resize(
        heatmap,
        (
            original_img.shape[1],
            original_img.shape[0]
        )
    )

    heatmap = np.clip(heatmap, 0, 1)

    colored_heatmap = cv2.applyColorMap(
        np.uint8(255 * heatmap),
        cv2.COLORMAP_JET
    )

    # Heatmap-dependent opacity
    opacity = alpha * heatmap[..., np.newaxis]

    blended_image = (
        original_img * (1 - opacity)
        + colored_heatmap * opacity
    )

    return np.clip(
        blended_image, 0, 255
    ).astype(np.uint8)
