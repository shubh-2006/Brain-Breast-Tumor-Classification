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
        description="Uncalibrated model probability score."
    )

    all_probs: dict[str, float]

    inference_ms: float = Field(
        ge=0.0,
        description="Model inference execution time in milliseconds."
    )


class ErrorResponse(BaseModel):
    detail: str | list[dict[str, Any]]