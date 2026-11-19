from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

MODEL_URL = "huggingface.co/prsubedi/solar-nlp-classifier"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_root_points_to_model():
    r = client.get("/")
    assert r.status_code == 200
    assert "running" in r.json()["message"]
    assert MODEL_URL in r.json()["model"]


def test_classify_points_to_model():
    r = client.post("/classify", json={"text": "test"})
    assert r.status_code == 501
    assert MODEL_URL in r.json()["detail"]
