import logging
from threading import RLock
from time import perf_counter

from backend.config import DEFAULT_MODEL, MODEL_REGISTRY
from backend.models.loader import load_evaluated_model

from backend.utils.preprocess import (
    decode_image,
    prepare_evaluated_input
)

from backend.utils.predict import predict_image

from backend.utils.gradcam import (
    get_gradcam_heatmap,
    overlay_gradcam
)


logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    pass


class TumorDetectionService:

    def __init__(self):
        self._models = {}
        self._lock = RLock()

    def _get_model(self, model_id):

        if model_id not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_id}")

        with self._lock:

            if model_id not in self._models:

                try:
                    self._models[model_id] = load_evaluated_model(model_id)

                except Exception as exc:
                    raise ModelUnavailableError(
                        f"Unable to load model: {model_id}"
                    ) from exc
            else:
                logger.debug("Using cached model: model=%s", model_id)

            return self._models[model_id]

    def loaded_models(self):

        with self._lock:
            return list(self._models.keys())

    def predict(self, uploaded_file, model_id=DEFAULT_MODEL):

        original_image = decode_image(uploaded_file)

        img_array = prepare_evaluated_input(
            original_image,
            model_id
        )

        with self._lock:

            model = self._get_model(model_id)

            start_time = perf_counter()

            label, confidence, all_probs = predict_image(
                model,
                img_array,
                temperature=MODEL_REGISTRY[model_id].temperature
            )

            elapsed_ms = (perf_counter() - start_time) * 1000

        logger.info(
            "Inference completed: model=%s inference_ms=%.2f",
            model_id,
            elapsed_ms
        )

        return {
            "model_id": model_id,
            "model_name": MODEL_REGISTRY[model_id].title,
            "prediction": label,
            "confidence": f"{confidence:.2%}",
            "score": confidence,
            "all_probs": all_probs,
            "inference_ms": round(elapsed_ms, 2)
        }

    def gradcam(
        self,
        uploaded_file,
        model_id=DEFAULT_MODEL,
        pred_index=None
    ):

        original_image = decode_image(uploaded_file)

        img_array = prepare_evaluated_input(
            original_image,
            model_id
        )

        with self._lock:

            model = self._get_model(model_id)

            start_time = perf_counter()
            heatmap = get_gradcam_heatmap(
                model,
                img_array,
                pred_index=pred_index
            )

        overlay = overlay_gradcam(original_image, heatmap)
        elapsed_ms = (perf_counter() - start_time) * 1000

        logger.debug(
            "Grad-CAM completed: model=%s elapsed_ms=%.2f",
            model_id,
            elapsed_ms
        )

        return overlay


tumor_service = TumorDetectionService()
