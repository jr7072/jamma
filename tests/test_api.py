import pytest
from fastapi.testclient import TestClient
from jamma.api.main import app
from jamma.models.registry import ModelRegistry

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_registry(tmp_path, monkeypatch):
    # Create a fresh registry for each test to avoid state leakage
    storage = tmp_path / "registry.json"
    reg = ModelRegistry(storage_path=str(storage))
    monkeypatch.setattr("jamma.api.main.registry", reg)


def test_api_tags_empty():
    response = client.get("/api/tags")
    assert response.status_code == 200
    assert response.json() == {"models": []}


def test_api_create_success(model_dir):
    # 'model_dir' contains 'test.gguf'
    payload = {
        "name": "test:v1",
        "content": "MODEL test.gguf",
    }
    response = client.post("/api/create", json=payload)
    assert response.status_code == 200
    assert response.json()["status"] == "success"

    # Verify it's now in tags
    tags_resp = client.get("/api/tags")
    models = tags_resp.json()["models"]
    assert len(models) == 1
    assert models[0]["name"] == "test:v1"
    assert "size" in models[0]
    assert "digest" in models[0]
    assert "capabilities" in models[0]


def test_api_create_missing_model(model_dir):
    payload = {
        "name": "bad:v1",
        "content": "MODEL missing.gguf",
    }
    response = client.post("/api/create", json=payload)
    assert response.status_code == 400
    assert "is not a valid GGUF model" in response.json()["detail"]
