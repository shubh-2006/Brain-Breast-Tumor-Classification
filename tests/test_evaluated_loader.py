import hashlib

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.models import loader
from backend.models.registry import EVALUATED_REGISTRY


@pytest.fixture
def staged_checkpoint(tmp_path, monkeypatch):
    data = b"test checkpoint contents"
    directory = tmp_path / "evaluated-v1"
    directory.mkdir()

    spec = replace(
        EVALUATED_REGISTRY["baseline"],
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest()
    )
    checkpoint = directory / spec.filename
    checkpoint.write_bytes(data)

    monkeypatch.setattr(loader, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(
        loader, "EVALUATED_REGISTRY", {"baseline": spec}
    )

    return checkpoint, spec


def test_evaluated_checkpoint_verified(staged_checkpoint):
    checkpoint, _ = staged_checkpoint

    assert loader.resolve_evaluated_model_path("baseline") == str(checkpoint)


@pytest.mark.parametrize("fault, error, message", [
    ("missing", FileNotFoundError, None),
    ("size", ValueError, "Checkpoint size mismatch"),
    ("digest", ValueError, "Checkpoint checksum mismatch")
])
def test_invalid_evaluated_checkpoint_rejected(
    staged_checkpoint, monkeypatch, fault, error, message
):
    checkpoint, spec = staged_checkpoint

    if fault == "missing":
        checkpoint.unlink()
    elif fault == "size":
        checkpoint.write_bytes(b"x")
    else:
        checkpoint.write_bytes(b"x" * spec.size_bytes)

    keras_load = Mock()
    monkeypatch.setattr(loader.tf.keras.models, "load_model", keras_load)

    with pytest.raises(error, match=message):
        loader.load_evaluated_model("baseline")

    keras_load.assert_not_called()


def test_evaluated_loader_contract(staged_checkpoint, monkeypatch):
    checkpoint, spec = staged_checkpoint
    model = SimpleNamespace(
        inputs=[SimpleNamespace(shape=(None, 128, 128, 3), dtype="float32")],
        outputs=[SimpleNamespace(shape=(None, 5))],
        count_params=Mock(return_value=spec.parameters)
    )

    keras_load = Mock(return_value=model)
    monkeypatch.setattr(loader.tf.keras.models, "load_model", keras_load)

    assert loader.load_evaluated_model("baseline") is model

    keras_load.assert_called_once_with(
        str(checkpoint), compile=False, safe_mode=True
    )


def test_evaluated_loader_rejects_parameter_mismatch(
    staged_checkpoint, monkeypatch
):
    _, spec = staged_checkpoint
    model = SimpleNamespace(
        inputs=[SimpleNamespace(shape=(None, 128, 128, 3), dtype="float32")],
        outputs=[SimpleNamespace(shape=(None, 5))],
        count_params=Mock(return_value=spec.parameters + 1)
    )
    monkeypatch.setattr(
        loader.tf.keras.models, "load_model", Mock(return_value=model)
    )

    with pytest.raises(ValueError, match="Parameter count mismatch"):
        loader.load_evaluated_model("baseline")


def test_unknown_evaluated_model():
    with pytest.raises(ValueError, match="Unknown evaluated model"):
        loader.resolve_evaluated_model_path("trig")


@pytest.mark.parametrize(
    "input_shapes, output_shapes, dtype, message",
    [
        (
            [(None, 128, 128, 3), (None, 128, 128, 3)],
            [(None, 5)],
            "float32",
            "Unexpected model structure"
        ),
        (
            [(None, 128, 128, 3)],
            [(None, 5), (None, 5)],
            "float32",
            "Unexpected model structure"
        ),
        (
            [(None, 64, 64, 3)],
            [(None, 5)],
            "float32",
            "Unexpected model input shape"
        ),
        (
            [(None, 128, 128, 3)],
            [(None, 6)],
            "float32",
            "Unexpected model output shape"
        ),
        (
            [(None, 128, 128, 3)],
            [(None, 5)],
            "float64",
            "Unexpected model input dtype"
        )
    ]
)
def test_evaluated_model_structure(
    staged_checkpoint,
    monkeypatch,
    input_shapes,
    output_shapes,
    dtype,
    message
):
    _, spec = staged_checkpoint

    model = SimpleNamespace(
        inputs=[
            SimpleNamespace(shape=shape, dtype=dtype)
            for shape in input_shapes
        ],
        outputs=[
            SimpleNamespace(shape=shape)
            for shape in output_shapes
        ],
        count_params=Mock(return_value=spec.parameters)
    )

    monkeypatch.setattr(
        loader.tf.keras.models, "load_model", Mock(return_value=model)
    )

    with pytest.raises(ValueError, match=message):
        loader.load_evaluated_model("baseline")
