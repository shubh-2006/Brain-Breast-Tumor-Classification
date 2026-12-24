from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest

from PIL import Image
from fastapi.testclient import TestClient

from backend import main as api
from backend.config import CLASSES, DEFAULT_MODEL, MODEL_REGISTRY
from backend.utils import service as service_module
from backend.utils.service import TumorDetectionService


@pytest.fixture
def mock_model():
    return Mock(
        return_value=np.array(
            [[0.05, 0.10, 0.15, 0.65, 0.05]]
        )
    )


@pytest.fixture
def mock_loader(monkeypatch, mock_model):
    loader = Mock(return_value=mock_model)

    monkeypatch.setattr(
        service_module,
        "load_evaluated_model",
        loader
    )

    return loader


@pytest.fixture
def client(monkeypatch, mock_loader):
    monkeypatch.setattr(
        api,
        "tumor_service",
        TumorDetectionService()
    )

    monkeypatch.setattr(
        service_module,
        "get_gradcam_heatmap",
        Mock(return_value=np.zeros((4, 4), dtype=np.float32))
    )

    with TestClient(api.app) as test_client:
        yield test_client


def upload(client, endpoint, image, model_id=None):
    data = {} if model_id is None else {"model_id": model_id}

    return client.post(
        endpoint,
        files={"file": ("sample.png", image, "image/png")},
        data=data
    )


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_models(client):
    response = client.get("/models")

    assert response.status_code == 200

    result = response.json()

    assert result["default_model"] == DEFAULT_MODEL

    assert result["models"] == [
        {
            "id": model_id,
            "name": spec.title,
            "loaded": False
        }
        for model_id, spec in MODEL_REGISTRY.items()
    ]


def test_frontend(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "MorphoTriad" in response.text

    stylesheet = client.get("/static/style.css")

    assert stylesheet.status_code == 200
    assert "text/css" in stylesheet.headers["content-type"]

    javascript = client.get("/static/app.js")

    assert javascript.status_code == 200


@pytest.mark.parametrize(
    "model_id",
    list(MODEL_REGISTRY)
)
def test_prediction(client, png_bytes, mock_loader, model_id):
    response = upload(
        client,
        "/predict",
        png_bytes,
        model_id
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"

    result = response.json()

    assert result["model_id"] == model_id
    assert result["model_name"] == MODEL_REGISTRY[model_id].title
    assert result["prediction"] == "Malignant"
    raw = np.array([0.05, 0.10, 0.15, 0.65, 0.05])
    temperature = MODEL_REGISTRY[model_id].temperature

    expected = raw ** (1.0 / temperature)
    expected /= expected.sum()

    assert result["score"] == pytest.approx(expected[3])
    assert result["confidence"] == f"{expected[3]:.2%}"
    assert result["all_probs"] == pytest.approx(
        dict(zip(CLASSES, expected))
    )
    assert result["inference_ms"] >= 0

    assert set(result["all_probs"]) == set(CLASSES)
    assert sum(result["all_probs"].values()) == pytest.approx(1.0)

    mock_loader.assert_called_once_with(model_id)


def test_default_model(client, png_bytes, mock_loader):
    response = upload(client, "/predict", png_bytes)

    assert response.status_code == 200
    assert response.json()["model_id"] == DEFAULT_MODEL

    mock_loader.assert_called_once_with(DEFAULT_MODEL)


def test_model_loading_status(client, png_bytes):
    response = upload(
        client,
        "/predict",
        png_bytes,
        "harmonic_spatial"
    )

    assert response.status_code == 200

    models = client.get("/models").json()["models"]

    loaded = {
        model["id"]: model["loaded"]
        for model in models
    }

    assert loaded == {
        "baseline": False,
        "harmonic_spatial": True,
        "matched_spatial": False,
        "original_trig": False,
        "resnet50": False
    }


def test_gradcam(client, png_bytes, sample_image, mock_loader):
    prediction = upload(
        client,
        "/predict",
        png_bytes,
        "harmonic_spatial"
    )

    assert prediction.status_code == 200

    response = upload(
        client,
        "/gradcam",
        png_bytes,
        "harmonic_spatial"
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"

    with Image.open(BytesIO(response.content)) as image:
        assert image.format == "PNG"
        assert image.size == sample_image.size

        np.testing.assert_array_equal(
            np.asarray(image.convert("RGB")),
            np.asarray(sample_image.convert("RGB"))
        )

    mock_loader.assert_called_once_with("harmonic_spatial")


def test_openapi_schema(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/health" in paths
    assert "/models" in paths

    for endpoint in ("/predict", "/gradcam"):
        responses = paths[endpoint]["post"]["responses"]

        assert {
            "200", "400", "413", "415",
            "422", "500", "503"
        }.issubset(responses)

    content = paths["/gradcam"]["post"]["responses"]["200"]["content"]

    assert "image/png" in content


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_unknown_model(client, png_bytes, mock_loader, endpoint):
    response = upload(
        client,
        endpoint,
        png_bytes,
        "unknown"
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Unknown model selected."

    mock_loader.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
@pytest.mark.parametrize("image", [b"", b"invalid image content"])
def test_invalid_image(client, mock_loader, endpoint, image):
    response = upload(client, endpoint, image)

    assert response.status_code == 422

    mock_loader.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_unsupported_format(
    client,
    sample_image,
    mock_loader,
    endpoint
):
    buffer = BytesIO()
    sample_image.save(buffer, format="BMP")

    response = client.post(
        endpoint,
        files={
            "file": (
                "sample.bmp",
                buffer.getvalue(),
                "image/bmp"
            )
        }
    )

    assert response.status_code == 415

    mock_loader.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_upload_size_limit(
    client,
    png_bytes,
    mock_loader,
    monkeypatch,
    endpoint
):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)

    response = upload(client, endpoint, png_bytes)

    assert response.status_code == 413

    mock_loader.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_missing_file(client, mock_loader, endpoint):
    response = client.post(
        endpoint,
        data={"model_id": "harmonic_spatial"}
    )

    assert response.status_code == 422

    mock_loader.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_model_unavailable(client, png_bytes, mock_loader, endpoint):
    mock_loader.side_effect = OSError("Model file unavailable")

    response = upload(client, endpoint, png_bytes)

    assert response.status_code == 503

    assert response.json() == {
        "detail": "The selected model is unavailable."
    }

    assert api.tumor_service.loaded_models() == []


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_internal_error(client, png_bytes, monkeypatch, endpoint):
    monkeypatch.setattr(
        api.tumor_service,
        endpoint.lstrip("/"),
        Mock(side_effect=RuntimeError("Private failure details"))
    )

    response = upload(client, endpoint, png_bytes)

    assert response.status_code == 500

    assert response.json() == {
        "detail": "An internal inference error occurred."
    }


def test_gradcam_encoding_failure(client, png_bytes, monkeypatch):
    monkeypatch.setattr(
        api.cv2,
        "imencode",
        Mock(return_value=(False, None))
    )

    response = upload(client, "/gradcam", png_bytes)

    assert response.status_code == 500

    assert response.json() == {
        "detail": "Unable to encode Grad-CAM image."
    }


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_legacy_model_id_not_exposed(client, png_bytes, mock_loader, endpoint):
    response = upload(client, endpoint, png_bytes, "trig")

    assert response.status_code == 400
    mock_loader.assert_not_called()

@pytest.mark.parametrize("public_demo", [True, False])
def test_demo_config(client, monkeypatch, public_demo):
    monkeypatch.setattr(api, "PUBLIC_DEMO", public_demo)

    response = client.get("/demo-config")

    assert response.status_code == 200
    assert response.json() == {"public_demo": public_demo}


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_public_demo_accepts_approved_image(
    client, monkeypatch, png_bytes, endpoint
):
    from hashlib import sha256

    monkeypatch.setattr(api, "PUBLIC_DEMO", True)
    monkeypatch.setattr(
        api,
        "DEMO_HASHES",
        frozenset({sha256(png_bytes).digest()})
    )

    response = upload(client, endpoint, png_bytes)

    assert response.status_code == 200


@pytest.mark.parametrize("endpoint", ["/predict", "/gradcam"])
def test_public_demo_rejects_unapproved_image(
    client, monkeypatch, png_bytes, mock_loader, endpoint
):
    monkeypatch.setattr(api, "PUBLIC_DEMO", True)
    monkeypatch.setattr(api, "DEMO_HASHES", frozenset())

    response = upload(client, endpoint, png_bytes)

    assert response.status_code == 403
    mock_loader.assert_not_called()
