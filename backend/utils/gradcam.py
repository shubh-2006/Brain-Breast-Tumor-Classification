
import cv2
import numpy as np
import tensorflow as tf


# Identify the final spatial feature layer
def find_last_conv_layer(model):

    # Preferred spatial feature layer for ResNet50
    for layer in model.layers:
        if layer.name == "conv5_block3_out":
            return layer.name

    conv_types = (
        "Conv2D",
        "TrigConv2D",
        "DepthwiseConv2D",
        "SeparableConv2D"
    )

    for layer in reversed(model.layers):

        if layer.__class__.__name__ in conv_types:
            if len(layer.output.shape) == 4:
                return layer.name

    raise ValueError("No suitable convolutional layer found.")


# Generate Grad-CAM heatmap
def get_gradcam_heatmap(
    model,
    img_array,
    layer_name=None,
    pred_index=None
):

    if layer_name is None:
        layer_name = find_last_conv_layer(model)

    target_layer = model.get_layer(layer_name)

    output_layer = model.layers[-1]

    if not isinstance(output_layer, tf.keras.layers.Dense):
        raise ValueError("Expected a Dense classification layer.")

    # Expose convolutional features and the input
    # to the final classification layer
    grad_model = tf.keras.Model(
        inputs=model.inputs[0],
        outputs=[
            target_layer.output,
            output_layer.input
        ]
    )

    image_tensor = tf.convert_to_tensor(
        img_array,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        tape.watch(image_tensor)

        conv_outputs, classifier_inputs = grad_model(
            image_tensor,
            training=False
        )

        # Reconstruct pre-softmax scores
        logits = tf.matmul(
            classifier_inputs,
            output_layer.kernel
        )

        if output_layer.use_bias:
            logits = logits + output_layer.bias

        if pred_index is None:
            pred_index = int(tf.argmax(logits[0]).numpy())

        if not 0 <= pred_index < int(logits.shape[-1]):
            raise ValueError("Invalid target class index.")

        class_score = logits[:, pred_index]

    # Calculate gradients
    grads = tape.gradient(
        class_score,
        conv_outputs
    )

    if grads is None:
        raise RuntimeError(
            "Unable to calculate Grad-CAM gradients."
        )

    # Compute average gradient for each channel
    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    # Weighted combination of feature maps
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    # Retain positive contributions
    heatmap = tf.maximum(heatmap, 0)

    # Safe normalization
    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    tf.debugging.assert_all_finite(
        heatmap,
        "Grad-CAM contains invalid values."
    )

    return heatmap.numpy()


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
