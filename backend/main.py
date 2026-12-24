from hashlib import sha256
import logging
from contextlib import asynccontextmanager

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
    FRONTEND_DIR,
    PUBLIC_DEMO
)

from backend.research import router as research_router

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

from backend.utils.logger import configure_logging

from backend.utils.service import (
    tumor_service,
    ModelUnavailableError
)


logger = logging.getLogger(__name__)

DEMO_EXAMPLE_NAMES = (
    "brain-no-tumor.jpg",
    "brain-tumor.jpg",
    "breast-normal.png",
    "breast-benign.png",
    "breast-malignant.png",
)

DEMO_HASHES = (
    frozenset(
        sha256(
            (FRONTEND_DIR / "examples" / name).read_bytes()
        ).digest()
        for name in DEMO_EXAMPLE_NAMES
    )
    if PUBLIC_DEMO
    else frozenset()
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    logger.info("%s %s started.", APP_NAME, APP_VERSION)

    try:
        yield
    finally:
        logger.info("%s stopped.", APP_NAME)


app = FastAPI(
    title=f"{APP_NAME} API",
    description=(
        f"{APP_DESCRIPTION} "
        "For educational and research purposes only."
    ),
    version=APP_VERSION,
    lifespan=lifespan
)


app.include_router(research_router)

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
    403: {
        "model": ErrorResponse,
        "description": "Image not approved for public demonstration"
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

@app.get("/demo-config", include_in_schema=False)
def demo_config():
    return {"public_demo": PUBLIC_DEMO}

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
    """Map upload and inference failures to HTTP responses."""

    operation_name = getattr(operation, "__name__", "inference")

    if model_id not in MODEL_REGISTRY:
        logger.warning(
            "Request rejected: operation=%s reason=unknown_model",
            operation_name
        )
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

        if PUBLIC_DEMO and sha256(data).digest() not in DEMO_HASHES:
           raise HTTPException(
            status_code=403,
            detail="The public demo supports approved example images only."
        )

        return operation(data, model_id)

    except ImageTooLargeError as exc:
        logger.warning(
            "Upload rejected: operation=%s model=%s reason=image_too_large",
            operation_name,
            model_id
        )
        raise HTTPException(
            status_code=413,
            detail=str(exc)
        ) from exc

    except UnsupportedImageError as exc:
        logger.warning(
            "Upload rejected: operation=%s model=%s reason=unsupported_format",
            operation_name,
            model_id
        )
        raise HTTPException(
            status_code=415,
            detail=str(exc)
        ) from exc

    except InvalidImageError as exc:
        logger.warning(
            "Upload rejected: operation=%s model=%s reason=invalid_image",
            operation_name,
            model_id
        )
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except ModelUnavailableError as exc:
        logger.error(
            "Model unavailable: operation=%s model=%s error=%s",
            operation_name,
            model_id,
            type(exc.__cause__ or exc).__name__
        )

        raise HTTPException(
            status_code=503,
            detail="The selected model is unavailable."
        ) from exc

    except HTTPException:
        raise


    except Exception as exc:
        logger.error(
            "Inference failed: operation=%s model=%s error=%s",
            operation_name,
            model_id,
            type(exc).__name__
        )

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
        logger.error(
            "Grad-CAM encoding failed: model=%s error=%s",
            model_id,
            type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to encode Grad-CAM image."
        ) from exc

    return Response(
        content=encoded.tobytes(),
        media_type="image/png",
        headers={"Cache-Control": "no-store"}
    )
