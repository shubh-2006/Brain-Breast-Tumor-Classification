
import os
from pathlib import Path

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
FRONTEND_DIR = BASE_DIR / "frontend"
PUBLIC_DEMO = os.getenv("MORPHOTRIAD_PUBLIC_DEMO", "0") == "1"


# Image configuration
IMG_SIZE = INPUT_SHAPE[0]
CLASSES = CLASS_ORDER


# Only verified evaluated checkpoints are available through the API.
MODEL_REGISTRY = EVALUATED_REGISTRY
DEFAULT_MODEL = "harmonic_spatial"
