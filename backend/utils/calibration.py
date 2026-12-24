import numpy as np


def temperature_scale(probabilities, temperature):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    temperature = float(temperature)

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "Temperature must be finite and positive."
        )

    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError(
            "Expected a one-dimensional probability vector."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ValueError("Invalid probability values.")

    if not np.isclose(
        probabilities.sum(),
        1.0,
        atol=1e-4
    ):
        raise ValueError("Probabilities must sum to 1.")

    logits = np.log(
        np.clip(probabilities, 1e-12, 1.0)
    )

    logits -= np.max(logits)

    with np.errstate(over="ignore", under="ignore"):
        scaled = np.exp(logits / temperature)

    return scaled / scaled.sum()