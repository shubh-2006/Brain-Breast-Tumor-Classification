
import os
from pathlib import Path
from dataclasses import dataclass

from backend.models.registry import (
    CLASS_ORDER,
    EVALUATED_REGISTRY,
    INPUT_SHAPE
)

APP_NAME = "MorphoTriad"
APP_VERSION = "0.1.0"
APP_DESCRIPTION = (
    "Explainable multi-model deep learning for "
    "brain and breast tumor image classification."
)

# Project directories

BASE_DIR = Path(__file__).resolve().parent.parent

ARTIFACTS_DIR = BASE_DIR / "Artifacts"
MODELS_DIR = BASE_DIR / "backend" / "models"
FRONTEND_DIR = BASE_DIR / "frontend"
PUBLIC_DEMO = os.getenv("MORPHOTRIAD_PUBLIC_DEMO", "0") == "1"


# Hugging Face configuration
HF_REPO_ID = os.getenv(
    "MORPHOTRIAD_HF_REPO_ID",
    os.getenv(
        "ONCOSCAN_HF_REPO_ID",
        "Shubh-2006/brain-beast-model"
    )
)

# Image configuration
IMG_SIZE = INPUT_SHAPE[0]
CLASSES = CLASS_ORDER


# Model configuration
@dataclass(frozen=True)
class ModelSpec:
    title: str
    filename: str
    color_order: str


LEGACY_MODEL_REGISTRY = {
    "baseline": ModelSpec(
        "Baseline CNN",
        "baseline_cnn.keras",
        "BGR"
    ),

    "resnet50": ModelSpec(
        "ResNet50",
        "resnet_model.keras",
        "BGR"
    ),

    "trig": ModelSpec(
        "Trigonometric CNN",
        "trig_model.keras",
        "RGB"
    )
}


LEGACY_DEFAULT_MODEL = "trig"

# Only verified evaluated checkpoints are available through the API.
MODEL_REGISTRY = EVALUATED_REGISTRY
DEFAULT_MODEL = "harmonic_spatial"
MODEL_FILENAME = MODEL_REGISTRY[DEFAULT_MODEL].filename
