import logging

import cv2

from fastapi import (
    FastAPI,
    File,
    Form,
    UploadFile,
    HTTPException
)

from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.config import (
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    DEFAULT_MODEL,
    MODEL_REGISTRY,
    FRONTEND_DIR
)

from backend.schemas import (
    HealthResponse,
    ModelsResponse,
    PredictionResponse,
    ErrorResponse
)

from backend.utils.preprocess import (
    MAX_UPLOAD_BYTES,
    InvalidImageError,
    UnsupportedImageError,
    ImageTooLargeError
)

from backend.utils.service import (
    tumor_service,
    ModelUnavailableError
)


logger = logging.getLogger(__name__)


app = FastAPI(
    title=f"{APP_NAME} API",
    description=(
        f"{APP_DESCRIPTION} "
        "For educational and research purposes only."
    ),
    version=APP_VERSION
)


app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static"
)


INFERENCE_ERRORS = {
    400: {
        "model": ErrorResponse,
        "description": "Unknown model"
    },
    413: {
        "model": ErrorResponse,
        "description": "Image too large"
    },
    415: {
        "model": ErrorResponse,
        "description": "Unsupported image format"
    },
    422: {
        "model": ErrorResponse,
        "description": "Invalid image or request"
    },
    500: {
        "model": ErrorResponse,
        "description": "Internal inference error"
    },
    503: {
        "model": ErrorResponse,
        "description": "Model unavailable"
    }
}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


@app.get(
    "/health",
    tags=["System"],
    response_model=HealthResponse
)
def health_check():
    return {"status": "ok"}


@app.get(
    "/models",
    tags=["System"],
    response_model=ModelsResponse
)
def list_models():

    loaded = tumor_service.loaded_models()

    return {
        "default_model": DEFAULT_MODEL,
        "models": [
            {
                "id": model_id,
                "name": spec.title,
                "loaded": model_id in loaded
            }
            for model_id, spec in MODEL_REGISTRY.items()
        ]
    }


def run_inference(file, model_id, operation):
    """Process an uploaded image and translate inference errors
    into appropriate HTTP responses.
    """

    if model_id not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail="Unknown model selected."
        )

    try:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)

        if len(data) > MAX_UPLOAD_BYTES:
            raise ImageTooLargeError(
                "Maximum upload size is 10 MB."
            )

        return operation(data, model_id)

    except ImageTooLargeError as exc:
        raise HTTPException(
            status_code=413,
            detail=str(exc)
        ) from exc

    except UnsupportedImageError as exc:
        raise HTTPException(
            status_code=415,
            detail=str(exc)
        ) from exc

    except InvalidImageError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except ModelUnavailableError as exc:
        logger.exception("Model loading failed.")

        raise HTTPException(
            status_code=503,
            detail="The selected model is unavailable."
        ) from exc

    except Exception as exc:
        logger.exception("Inference failed.")

        raise HTTPException(
            status_code=500,
            detail="An internal inference error occurred."
        ) from exc


@app.post(
    "/predict",
    tags=["Inference"],
    response_model=PredictionResponse,
    responses=INFERENCE_ERRORS
)
def predict(
    response: Response,
    file: UploadFile = File(...),
    model_id: str = Form(DEFAULT_MODEL)
):

    result = run_inference(
        file,
        model_id,
        tumor_service.predict
    )

    response.headers["Cache-Control"] = "no-store"

    return result


@app.post(
    "/gradcam",
    tags=["Explainability"],
    response_class=Response,
    responses={
        **INFERENCE_ERRORS,
        200: {
            "description": "Grad-CAM heatmap overlay",
            "content": {
                "image/png": {
                    "schema": {
                        "type": "string",
                        "format": "binary"
                    }
                }
            }
        }
    }
)
def gradcam(
    file: UploadFile = File(...),
    model_id: str = Form(DEFAULT_MODEL)
):

    overlay = run_inference(
        file,
        model_id,
        tumor_service.gradcam
    )

    try:
        success, encoded = cv2.imencode(".png", overlay)

        if not success:
            raise RuntimeError("PNG encoding failed.")

    except (cv2.error, RuntimeError) as exc:
        logger.exception("Grad-CAM encoding failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to encode Grad-CAM image."
        ) from exc

    return Response(
        content=encoded.tobytes(),
        media_type="image/png",
        headers={"Cache-Control": "no-store"}
    )