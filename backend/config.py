
import os
from pathlib import Path
from dataclasses import dataclass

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
LOGS_DIR = BASE_DIR / "backend" / "logs"
FRONTEND_DIR = BASE_DIR / "frontend"


# Hugging Face configuration
HF_REPO_ID = os.getenv(
    "MORPHOTRIAD_HF_REPO_ID",
    os.getenv(
        "ONCOSCAN_HF_REPO_ID",
        "Shubh-2006/brain-beast-model"
    )
)

# Image configuration
IMG_SIZE = 128

CLASSES = (
    "No Tumor",
    "Tumor",
    "Benign",
    "Malignant",
    "Normal"
)


# Model configuration
@dataclass(frozen=True)
class ModelSpec:
    title: str
    filename: str
    color_order: str


MODEL_REGISTRY = {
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


DEFAULT_MODEL = "trig"

# Compatibility with the original loader for now
MODEL_FILENAME = MODEL_REGISTRY[DEFAULT_MODEL].filename
