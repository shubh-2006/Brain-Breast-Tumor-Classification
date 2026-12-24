"""Read-only research evidence endpoints; no inference or model loading."""
import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

logger = logging.getLogger(__name__)
router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent.parent
SUMMARY_PATH = BASE_DIR / "backend" / "research-summary.json"
DEPLOYMENT_PATH = BASE_DIR / "backend" / "models" / "deployment-manifest.json"
PAGE_PATH = BASE_DIR / "frontend" / "research.html"


def _reject_nonfinite(value):
    raise ValueError(f"Nonfinite JSON number: {value}")


def load_research_summary(summary_path=None, deployment_path=None):
    """Require the evidence to match the application's deployment manifest."""
    summary_path = SUMMARY_PATH if summary_path is None else Path(summary_path)
    deployment_path = DEPLOYMENT_PATH if deployment_path is None else Path(deployment_path)

    summary = json.loads(
        summary_path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite
    )
    deployment = json.loads(
        deployment_path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite
    )

    if summary["schema_version"] != 1 or summary["project"] != "MorphoTriad":
        raise ValueError("Unsupported research summary.")

    if summary["deployment"] != deployment:
        raise ValueError("Research evidence does not match deployment manifest.")

    digest = deployment["manifest_sha256"]
    if (
        summary["manifest_sha256"] != digest
        or summary["dataset_audit"]["manifest_sha256"] != digest
        or summary["training_protocol"]["manifest_sha256"] != digest
        or summary["class_order"] != deployment["class_order"]
    ):
        raise ValueError("Dataset provenance mismatch.")

    models = {entry["model"]: entry for entry in deployment["models"]}
    for field in ("validation_results", "test_results", "selected_checkpoint_results"):
        entries = summary[field]
        if len(entries) != len(models) or {entry["model"] for entry in entries} != set(models):
            raise ValueError(f"Incomplete research section: {field}")

    for entry in summary["selected_checkpoint_results"]:
        spec = models[entry["model"]]
        if entry["seed"] != spec["seed"] or entry["parameters"] != spec["parameters"]:
            raise ValueError("Selected checkpoint metadata mismatch.")

    for field in (
        "individual_test_runs", "class_level_results", "confidence_intervals",
        "paired_comparisons", "calibration_results", "inference_benchmarks",
        "localization", "limitations", "benchmark_environment"
    ):
        if not summary[field]:
            raise ValueError(f"Missing research section: {field}")

    return summary


@router.get("/research", include_in_schema=False)
def research_page():
    return FileResponse(PAGE_PATH)


@router.get("/api/research", tags=["Research"])
def research_evidence():
    try:
        return load_research_summary()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.error("Research evidence unavailable: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Verified research evidence is unavailable."
        ) from exc
