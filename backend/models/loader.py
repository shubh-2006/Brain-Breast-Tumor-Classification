import logging
from time import perf_counter

import numpy as np
import tensorflow as tf

from huggingface_hub import hf_hub_download

from backend.config import (
    ARTIFACTS_DIR,
    HF_REPO_ID,
    MODEL_REGISTRY,
    DEFAULT_MODEL,
    IMG_SIZE,
    CLASSES
)


logger = logging.getLogger(__name__)


# Keep the original serialization namespace for existing model artifacts.
@tf.keras.utils.register_keras_serializable(package="OncoScan")
class TrigConv2D(tf.keras.layers.Layer):

    def __init__(
        self,
        filters,
        kernel_size,
        frequency=1.0,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.filters = filters
        self.kernel_size = kernel_size
        self.frequency = frequency

    def build(self, input_shape):

        kernels = []

        x = np.linspace(-1, 1, self.kernel_size)
        y = np.linspace(-1, 1, self.kernel_size)

        x_grid, y_grid = np.meshgrid(x, y)

        for i in range(self.filters):

            if i % 2 == 0:
                kernel = np.sin(
                    self.frequency * (x_grid + y_grid)
                )
            else:
                kernel = np.cos(
                    self.frequency * (x_grid + y_grid)
                )

            kernel = kernel[:, :, np.newaxis, np.newaxis]

            kernel = np.repeat(
                kernel,
                int(input_shape[-1]),
                axis=2
            )

            kernels.append(kernel)

        self.kernel = np.concatenate(
            kernels, axis=3
        ).astype(np.float32)

        super().build(input_shape)

    def call(self, inputs):

        kernel = tf.convert_to_tensor(
            self.kernel,
            dtype=inputs.dtype
        )

        return tf.nn.conv2d(
            inputs,
            kernel,
            strides=[1, 1, 1, 1],
            padding="SAME"
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "frequency": self.frequency
        })

        return config


def resolve_model_path(model_id, source="auto"):

    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_id}")

    if source not in ("auto", "local", "hub"):
        raise ValueError("Source must be auto, local or hub")

    model_spec = MODEL_REGISTRY[model_id]

    local_path = ARTIFACTS_DIR / model_spec.filename

    if source != "hub" and local_path.is_file():

        logger.info("Loading model: model=%s source=local", model_id)

        return str(local_path)

    if source == "local":
        raise FileNotFoundError(local_path)

    logger.info("Retrieving model: model=%s source=hub", model_id)

    return hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=model_spec.filename
    )


def load_model(model_id=DEFAULT_MODEL, source="auto"):

    start_time = perf_counter()
    model_path = resolve_model_path(model_id, source)

    custom_objects = {}

    if model_id == "trig":
        custom_objects = {
            "TrigConv2D": TrigConv2D,
            "OncoScan>TrigConv2D": TrigConv2D
        }

    model = tf.keras.models.load_model(
        model_path,
        custom_objects=custom_objects,
        compile=False,
        safe_mode=True
    )

    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError("Unexpected model structure")

    if tuple(model.inputs[0].shape[1:]) != (IMG_SIZE, IMG_SIZE, 3):
        raise ValueError("Unexpected model input shape")

    if tuple(model.outputs[0].shape[1:]) != (len(CLASSES),):
        raise ValueError("Unexpected number of output classes")

    elapsed_ms = (perf_counter() - start_time) * 1000
    logger.info(
        "Model ready: model=%s elapsed_ms=%.2f",
        model_id,
        elapsed_ms
    )

    return model
