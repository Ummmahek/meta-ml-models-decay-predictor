from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body


def test_predict_endpoint_needs_history():
    payload = {
        "model_id": "test_model",
        "metrics_history": [
            {"day": i, "accuracy": 0.9 - i * 0.01, "avg_confidence": 0.95, "confidence_std": 0.05}
            for i in range(7)
        ],
    }
    response = client.post("/predict", json=payload)
    assert response.status_code in (200, 503, 400)


def test_meta_model_health_endpoint():
    response = client.get("/meta_model_health")
    assert response.status_code == 200


