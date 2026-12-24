import json

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import research


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(research.router)
    return TestClient(app)


def test_research_page(client):
    response = client.get("/research")
    assert response.status_code == 200
    assert "Research dashboard" in response.text


def test_research_summary_matches_manifest(client):
    response = client.get("/api/research")
    assert response.status_code == 200
    summary = response.json()
    manifest = json.loads(research.DEPLOYMENT_PATH.read_text(encoding="utf-8"))
    assert summary["deployment"] == manifest
    assert summary["manifest_sha256"] == manifest["manifest_sha256"]
    assert len(summary["test_results"]) == 5
    assert len(summary["individual_test_runs"]) == 15
    assert summary["localization"]["evaluated_images"] == 164


def test_research_missing_evidence_returns_503(client, monkeypatch, tmp_path):
    monkeypatch.setattr(research, "SUMMARY_PATH", tmp_path / "missing.json")
    response = client.get("/api/research")
    assert response.status_code == 503
    assert response.json()["detail"] == "Verified research evidence is unavailable."


def test_research_mismatched_deployment_rejected(client, monkeypatch, tmp_path):
    summary = research.load_research_summary()
    summary["deployment"]["models"][0]["seed"] = 999
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(research, "SUMMARY_PATH", path)
    assert client.get("/api/research").status_code == 503


def test_research_mismatched_dataset_provenance_rejected(client, monkeypatch, tmp_path):
    summary = research.load_research_summary()
    summary["manifest_sha256"] = "0" * 64
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(research, "SUMMARY_PATH", path)
    assert client.get("/api/research").status_code == 503
