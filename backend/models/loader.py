import logging

from hashlib import file_digest
from time import perf_counter

import tensorflow as tf

from huggingface_hub import hf_hub_download

from backend.config import (
    ARTIFACTS_DIR,
    HF_REPO_ID,
    LEGACY_MODEL_REGISTRY,
    LEGACY_DEFAULT_MODEL,
    IMG_SIZE,
    CLASSES
)

# Importing these classes registers the exact serialized custom layers.
from backend.models.layers import (
    TrigConv2D,
    ResNetPreprocessing,
    HarmonicFilterBank
)

from backend.models.registry import (
    EVALUATED_REGISTRY,
    INPUT_SHAPE,
    INPUT_DTYPE,
    CLASS_ORDER
)


logger = logging.getLogger(__name__)


def resolve_model_path(model_id, source="auto"):

    if model_id not in LEGACY_MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_id}")

    if source not in ("auto", "local", "hub"):
        raise ValueError("Source must be auto, local or hub")

    model_spec = LEGACY_MODEL_REGISTRY[model_id]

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


def load_model(model_id=LEGACY_DEFAULT_MODEL, source="auto"):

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


def resolve_evaluated_model_path(model_id):
    """Resolve only the locally staged, checksum-verified evaluated checkpoint."""

    if model_id not in EVALUATED_REGISTRY:
        raise ValueError(f"Unknown evaluated model: {model_id}")

    spec = EVALUATED_REGISTRY[model_id]
    model_path = ARTIFACTS_DIR / "evaluated-v1" / spec.filename

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if model_path.stat().st_size != spec.size_bytes:
        raise ValueError(f"Checkpoint size mismatch: {model_id}")

    with model_path.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()

    if checksum != spec.sha256:
        raise ValueError(f"Checkpoint checksum mismatch: {model_id}")

    logger.info("Checkpoint verified: model=%s", model_id)

    return str(model_path)


def load_evaluated_model(model_id):
    """Load the audited checkpoint; never fall back to legacy or hub artifacts."""

    start_time = perf_counter()
    model_path = resolve_evaluated_model_path(model_id)
    spec = EVALUATED_REGISTRY[model_id]

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        safe_mode=True
    )

    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError("Unexpected model structure.")

    if tuple(model.inputs[0].shape[1:]) != INPUT_SHAPE:
        raise ValueError("Unexpected model input shape.")

    if tuple(model.outputs[0].shape[1:]) != (len(CLASS_ORDER),):
        raise ValueError("Unexpected model output shape.")

    if tf.as_dtype(model.inputs[0].dtype) != tf.as_dtype(INPUT_DTYPE):
        raise ValueError("Unexpected model input dtype.")

    if model.count_params() != spec.parameters:
        raise ValueError(f"Parameter count mismatch: {model_id}")

    elapsed_ms = (perf_counter() - start_time) * 1000

    logger.info(
        "Evaluated model ready: model=%s seed=%s "
        "parameters=%s elapsed_ms=%.2f",
        model_id,
        spec.seed,
        spec.parameters,
        elapsed_ms
    )

    return model
