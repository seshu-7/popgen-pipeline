"""Serving smoke + contract tests for the FastAPI app."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from serve.api import create_app

from popgen.config import PopgenConfig


@pytest.fixture
def client(analyzed: PopgenConfig) -> TestClient:
    # The context-manager form triggers FastAPI's lifespan, loading the model.
    with TestClient(create_app(analyzed)) as c:
        yield c


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_metadata(client: TestClient) -> None:
    r = client.get("/metadata")
    assert r.status_code == 200
    body = r.json()
    assert set(body["classes"]) == {"AFR", "AMR", "EAS", "EUR", "SAS"}
    assert body["n_features"] > 0
    assert body["n_samples"] == 60
    assert 0.0 <= body["accuracy"] <= 1.0


def test_samples_listing(client: TestClient) -> None:
    r = client.get("/samples?limit=5")
    assert r.status_code == 200
    body = r.json()
    assert body["n_samples"] == 60
    assert len(body["samples"]) == 5


def test_predict_by_sample_id(client: TestClient) -> None:
    sample = client.get("/samples?limit=1").json()["samples"][0]
    r = client.post("/predict", json={"sample_id": sample})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_super_pop"] in {"AFR", "AMR", "EAS", "EUR", "SAS"}
    assert body["actual_super_pop"] is not None
    total = sum(body["probabilities"].values())
    assert total == pytest.approx(1.0, abs=1e-6)


def test_predict_get_form(client: TestClient) -> None:
    sample = client.get("/samples?limit=1").json()["samples"][0]
    r = client.get(f"/predict/{sample}")
    assert r.status_code == 200
    assert "predicted_super_pop" in r.json()


def test_predict_by_feature_vector(client: TestClient) -> None:
    n = client.get("/metadata").json()["n_features"]
    r = client.post("/predict", json={"features": [0.0] * n})
    assert r.status_code == 200
    assert r.json()["predicted_super_pop"] in {"AFR", "AMR", "EAS", "EUR", "SAS"}


def test_predict_wrong_feature_length_is_422(client: TestClient) -> None:
    r = client.post("/predict", json={"features": [0.0, 1.0]})
    assert r.status_code == 422


def test_predict_unknown_sample_is_404(client: TestClient) -> None:
    r = client.post("/predict", json={"sample_id": "NOT_A_SAMPLE"})
    assert r.status_code == 404


def test_predict_requires_input(client: TestClient) -> None:
    r = client.post("/predict", json={})
    assert r.status_code == 422


def test_dashboard_renders_svg(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "<svg" in r.text
    assert "population structure" in r.text
