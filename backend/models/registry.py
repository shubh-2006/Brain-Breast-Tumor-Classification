import json
import math
import re

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


MANIFEST_PATH = Path(__file__).with_name(
    "deployment-manifest.json"
)

CLASS_ORDER = (
    "No Tumor",
    "Tumor",
    "Benign",
    "Malignant",
    "Normal"
)

INPUT_SHAPE = (128, 128, 3)
INPUT_DTYPE = "float32"
COLOR_ORDER = "RGB"
INPUT_RANGE = (0.0, 1.0)


MODEL_TITLES = {
    "baseline": "Baseline CNN",
    "harmonic_spatial": "Harmonic Spatial CNN",
    "matched_spatial": "Matched Spatial CNN",
    "original_trig": "Original Trigonometric CNN",
    "resnet50": "ResNet50"
}


@dataclass(frozen=True)
class EvaluatedModelSpec:

    title: str
    filename: str
    seed: int
    parameters: int
    fixed_filter_values: int
    temperature: float
    size_bytes: int
    sha256: str
    color_order: str = COLOR_ORDER


def load_registry(path=MANIFEST_PATH):

    manifest = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    if tuple(manifest["class_order"]) != CLASS_ORDER:
        raise ValueError("Unexpected deployment class order.")

    if tuple(manifest["input_shape"]) != INPUT_SHAPE:
        raise ValueError("Unexpected deployment input shape.")

    if manifest["input_dtype"] != INPUT_DTYPE:
        raise ValueError("Unexpected deployment input dtype.")

    if manifest["color_order"] != COLOR_ORDER:
        raise ValueError("Unexpected deployment color order.")

    if tuple(manifest["input_range"]) != INPUT_RANGE:
        raise ValueError("Unexpected deployment input range.")

    entries = manifest["models"]

    if (
        len(entries) != len(MODEL_TITLES)
        or {entry["model"] for entry in entries}
        != set(MODEL_TITLES)
    ):
        raise ValueError("Unexpected deployment model registry.")

    registry = {}

    for entry in entries:

        model_id = entry["model"]

        if entry["filename"] != f"{model_id}.keras":
            raise ValueError(
                f"Unexpected filename: {model_id}"
            )

        temperature = float(entry["temperature"])

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                f"Invalid temperature: {model_id}"
            )

        checksum = entry["deployment_sha256"]

        if not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError(
                f"Invalid checksum: {model_id}"
            )

        if (
            entry["parameters"] <= 0
            or entry["size_bytes"] <= 0
            or entry["fixed_filter_values"] < 0
        ):
            raise ValueError(
                f"Invalid model metadata: {model_id}"
            )

        registry[model_id] = EvaluatedModelSpec(
            title=MODEL_TITLES[model_id],
            filename=entry["filename"],
            seed=entry["seed"],
            parameters=entry["parameters"],
            fixed_filter_values=entry["fixed_filter_values"],
            temperature=temperature,
            size_bytes=entry["size_bytes"],
            sha256=checksum
        )

    return MappingProxyType(registry)


EVALUATED_REGISTRY = load_registry()