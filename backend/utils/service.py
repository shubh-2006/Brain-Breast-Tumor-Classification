from threading import RLock
from time import perf_counter

from backend.config import DEFAULT_MODEL, MODEL_REGISTRY
from backend.models.loader import load_model

from backend.utils.preprocess import (
    decode_image,
    prepare_input
)

from backend.utils.predict import predict_image

from backend.utils.gradcam import (
    get_gradcam_heatmap,
    overlay_gradcam
)


class ModelUnavailableError(RuntimeError):
    pass


class TumorDetectionService:

    def __init__(self):
        self._models = {}
        self._lock = RLock()

    # Load and cache models
    def _get_model(self, model_id):

        if model_id not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_id}")

        with self._lock:

            if model_id not in self._models:

                try:
                    self._models[model_id] = load_model(model_id)

                except Exception as exc:
                    raise ModelUnavailableError(
                        f"Unable to load model: {model_id}"
                    ) from exc

            return self._models[model_id]

    # Return currently loaded models
    def loaded_models(self):

        with self._lock:
            return list(self._models.keys())

    # Classification pipeline
    def predict(self, uploaded_file, model_id=DEFAULT_MODEL):

        original_image = decode_image(uploaded_file)

        img_array = prepare_input(
            original_image,
            model_id
        )

        with self._lock:

            model = self._get_model(model_id)

            start_time = perf_counter()

            label, confidence, all_probs = predict_image(
                model,
                img_array
            )

            elapsed_ms = (perf_counter() - start_time) * 1000

        return {
            "model_id": model_id,
            "model_name": MODEL_REGISTRY[model_id].title,
            "prediction": label,
            "confidence": f"{confidence:.2%}",
            "score": confidence,
            "all_probs": all_probs,
            "inference_ms": round(elapsed_ms, 2)
        }

    # Explainability pipeline
    def gradcam(
        self,
        uploaded_file,
        model_id=DEFAULT_MODEL,
        pred_index=None
    ):

        original_image = decode_image(uploaded_file)

        img_array = prepare_input(
            original_image,
            model_id
        )

        with self._lock:

            model = self._get_model(model_id)

            heatmap = get_gradcam_heatmap(
                model,
                img_array,
                pred_index=pred_index
            )

        return overlay_gradcam(original_image, heatmap)


# Shared service instance
tumor_service = TumorDetectionService()