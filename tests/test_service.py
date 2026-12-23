
from unittest.mock import Mock, call

import numpy as np
import pytest

from backend.config import IMG_SIZE

from backend.utils import service as service_module

from backend.utils.service import (
    TumorDetectionService,
    ModelUnavailableError
)

from backend.utils.preprocess import (
    decode_image,
    InvalidImageError
)


@pytest.fixture
def model():
    return Mock(
        return_value=np.array([
            [0.05, 0.10, 0.15, 0.65, 0.05]
        ])
    )


@pytest.fixture
def model_loader(monkeypatch, model):
    loader = Mock(return_value=model)

    monkeypatch.setattr(
        service_module,
        "load_model",
        loader
    )

    return loader


@pytest.fixture
def service(model_loader):
    return TumorDetectionService()


@pytest.fixture
def heatmap_generator(monkeypatch):
    generator = Mock(
        return_value=np.zeros(
            (4, 4),
            dtype=np.float32
        )
    )

    monkeypatch.setattr(
        service_module,
        "get_gradcam_heatmap",
        generator
    )

    return generator


def test_no_models_loaded(service, model_loader):
    assert service.loaded_models() == []
    model_loader.assert_not_called()


@pytest.mark.parametrize("model_id, model_name", [
    ("baseline", "Baseline CNN"),
    ("resnet50", "ResNet50"),
    ("trig", "Trigonometric CNN")
])
def test_prediction_response(
    service,
    model_loader,
    png_bytes,
    model_id,
    model_name
):
    result = service.predict(png_bytes, model_id)

    assert result["model_id"] == model_id
    assert result["model_name"] == model_name
    assert result["prediction"] == "Malignant"
    assert result["confidence"] == "65.00%"
    assert result["score"] == pytest.approx(0.65)
    assert result["inference_ms"] >= 0

    assert sum(
        result["all_probs"].values()
    ) == pytest.approx(1.0)

    model_loader.assert_called_once_with(model_id)

    assert service.loaded_models() == [model_id]


def test_repeated_predictions_reuse_model(
    service,
    model_loader,
    model,
    png_bytes
):
    service.predict(png_bytes, "trig")
    service.predict(png_bytes, "trig")

    model_loader.assert_called_once_with("trig")

    assert model.call_count == 2
    assert service.loaded_models() == ["trig"]


def test_models_cached_separately(
    service,
    model_loader,
    model,
    png_bytes
):
    baseline_model = Mock(
        return_value=model.return_value.copy()
    )

    model_loader.side_effect = [
        baseline_model,
        model
    ]

    service.predict(png_bytes, "baseline")
    service.predict(png_bytes, "trig")
    service.predict(png_bytes, "baseline")

    assert model_loader.call_args_list == [
        call("baseline"),
        call("trig")
    ]

    assert baseline_model.call_count == 2
    assert model.call_count == 1

    assert set(service.loaded_models()) == {
        "baseline",
        "trig"
    }


def test_model_loading_failure(
    service,
    model_loader,
    png_bytes
):
    error = OSError("Model artifact unavailable")
    model_loader.side_effect = error

    with pytest.raises(
        ModelUnavailableError,
        match="Unable to load model: trig"
    ) as exc_info:
        service.predict(png_bytes, "trig")

    assert exc_info.value.__cause__ is error
    assert service.loaded_models() == []


def test_failed_load_can_be_retried(
    service,
    model_loader,
    model,
    png_bytes
):
    model_loader.side_effect = [
        RuntimeError("Temporary loading failure"),
        model
    ]

    with pytest.raises(ModelUnavailableError):
        service.predict(png_bytes, "trig")

    result = service.predict(png_bytes, "trig")

    assert result["prediction"] == "Malignant"
    assert model_loader.call_count == 2
    assert service.loaded_models() == ["trig"]


def test_unknown_model_not_loaded(
    service,
    model_loader,
    png_bytes
):
    with pytest.raises(ValueError, match="Unknown model"):
        service.predict(png_bytes, "unknown")

    model_loader.assert_not_called()


def test_invalid_image_not_loaded(service, model_loader):
    with pytest.raises(InvalidImageError):
        service.predict(b"invalid image", "trig")

    model_loader.assert_not_called()


def test_gradcam_reuses_cached_model(
    service,
    model_loader,
    model,
    heatmap_generator,
    png_bytes
):
    service.predict(png_bytes, "trig")

    overlay = service.gradcam(png_bytes, "trig")

    model_loader.assert_called_once_with("trig")
    heatmap_generator.assert_called_once()

    args, kwargs = heatmap_generator.call_args

    assert args[0] is model
    assert args[1].shape == (1, IMG_SIZE, IMG_SIZE, 3)
    assert kwargs["pred_index"] is None

    assert overlay.dtype == np.uint8

    np.testing.assert_array_equal(
        overlay,
        decode_image(png_bytes)
    )


def test_gradcam_forwards_target_class(
    service,
    model_loader,
    heatmap_generator,
    png_bytes
):
    service.gradcam(
        png_bytes,
        "trig",
        pred_index=1
    )

    model_loader.assert_called_once_with("trig")

    assert heatmap_generator.call_args.kwargs[
        "pred_index"
    ] == 1
