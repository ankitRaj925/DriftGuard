import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID_PAYLOAD = {
    "duration": 24,
    "credit_amount": 5000,
    "installment_commitment": 3,
    "residence_since": 2,
    "age": 35,
    "existing_credits": 1,
    "num_dependents": 1,
}


class DummyModel:
    """Stands in for the trained model so tests don't need model.pkl."""

    def predict_proba(self, X):
        return np.array([[0.7, 0.3]])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("app.api.routes.get_model", lambda: DummyModel())
    # Not using `with`, so the background scheduler is not started
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_probability(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["default_probability"] == 0.3
    assert body["prediction"] == 0


def test_predict_rejects_invalid_age(client):
    payload = {**VALID_PAYLOAD, "age": -5}
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_missing_field(client):
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "duration"}
    assert client.post("/predict", json=payload).status_code == 422


def test_metrics_endpoint_exposes_driftguard_metrics(client):
    client.post("/predict", json=VALID_PAYLOAD)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "driftguard_predictions_total" in response.text