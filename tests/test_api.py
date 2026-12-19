import pytest
from fastapi.testclient import TestClient
from jamma.api.main import app

client = TestClient(app)


def test_api_tags_empty():
    response = client.get("/api/tags")
    assert response.status_code == 200
    assert response.json() == {"models": []}


def test_api_create_success():
    payload = {
        "name": "test:v1",
        "content": "FROM llama-cpp:latest\nVOLUME /tmp:/models\nMODEL /models/test.gguf",
    }
    response = client.post("/api/create", json=payload)
    assert response.status_code == 200
    assert response.json()["status"] == "success"

    # Verify it's now in tags
    tags_resp = client.get("/api/tags")
    assert any(m["name"] == "test:v1" for m in tags_resp.json()["models"])


def test_api_create_invalid_path():
    payload = {
        "name": "bad:v1",
        "content": "FROM llama-cpp:latest\nVOLUME /tmp:/models\nMODEL /wrong/path.gguf",
    }
    response = client.post("/api/create", json=payload)
    assert response.status_code == 400
    assert "must reside within one of the defined volumes" in response.json()["detail"]
