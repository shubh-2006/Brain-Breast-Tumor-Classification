import numpy as np
import tensorflow as tf

keras = tf.keras
layers = keras.layers


@keras.utils.register_keras_serializable(package="OncoScan")
class TrigConv2D(layers.Layer):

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

        coordinates = np.linspace(-1, 1, self.kernel_size)

        x_grid, y_grid = np.meshgrid(
            coordinates,
            coordinates
        )

        angle = self.frequency * (x_grid + y_grid)

        kernels = [
            np.sin(angle) if i % 2 == 0 else np.cos(angle)
            for i in range(self.filters)
        ]

        bank = np.stack(kernels, axis=-1)

        self.kernel = np.repeat(
            bank[:, :, np.newaxis, :],
            int(input_shape[-1]),
            axis=2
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

        return {
            **super().get_config(),
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "frequency": self.frequency
        }


@keras.utils.register_keras_serializable(package="MorphoTriad")
class ResNetPreprocessing(layers.Layer):

    def call(self, inputs):

        return keras.applications.resnet50.preprocess_input(
            inputs * 255.0
        )


@keras.utils.register_keras_serializable(package="MorphoTriad")
class HarmonicFilterBank(layers.Layer):

    def __init__(
        self,
        kernel_size=5,
        frequencies=(0.15, 0.30),
        orientations=(0, 45, 90, 135),
        **kwargs
    ):
        super().__init__(**kwargs)

        self.kernel_size = kernel_size
        self.frequencies = tuple(frequencies)
        self.orientations = tuple(orientations)

    def build(self, input_shape):

        coordinates = (
            np.arange(self.kernel_size, dtype=np.float32)
            - (self.kernel_size - 1) / 2
        )

        x_grid, y_grid = np.meshgrid(
            coordinates,
            coordinates
        )

        kernels = []

        for frequency in self.frequencies:

            for orientation in self.orientations:

                theta = np.deg2rad(orientation)

                direction = (
                    x_grid * np.cos(theta)
                    + y_grid * np.sin(theta)
                )

                angle = (
                    2 * np.pi * frequency * direction
                )

                for kernel in (np.sin(angle), np.cos(angle)):

                    kernel = kernel - kernel.mean()

                    norm = np.linalg.norm(kernel)

                    kernel = kernel / max(norm, 1e-8)

                    kernels.append(kernel)

        bank = np.stack(kernels, axis=-1)

        channels = int(input_shape[-1])

        self.kernel = (
            np.repeat(
                bank[:, :, np.newaxis, :],
                channels,
                axis=2
            ) / np.sqrt(channels)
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

        return {
            **super().get_config(),
            "kernel_size": self.kernel_size,
            "frequencies": list(self.frequencies),
            "orientations": list(self.orientations)
        }