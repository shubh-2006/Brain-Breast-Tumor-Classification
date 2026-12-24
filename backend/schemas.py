from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ModelInfo(BaseModel):
    id: str
    name: str
    loaded: bool


class ModelsResponse(BaseModel):
    default_model: str
    models: list[ModelInfo]


class PredictionResponse(BaseModel):
    model_id: str
    model_name: str
    prediction: str

    confidence: str

    score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Temperature-calibrated model probability score. "
            "Not an estimate of clinical diagnostic certainty."
        )
    )

    all_probs: dict[str, float] = Field(
        description="Temperature-calibrated scores for the five classes."
    )

    inference_ms: float = Field(
        ge=0.0,
        description="Model inference execution time in milliseconds."
    )


class ErrorResponse(BaseModel):
    detail: str | list[dict[str, Any]]
