from pathlib import Path

from fastapi.testclient import TestClient

import service.app as inference


def test_health_reports_missing_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(inference, "CHECKPOINT", tmp_path / "missing.pt")
    response = TestClient(inference.app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "checkpoint_missing"
    assert response.json()["device"] == "cpu"


def test_generate_requires_bearer_token(monkeypatch, tmp_path):
    checkpoint = tmp_path / "pilot.pt"
    checkpoint.write_bytes(b"test-checkpoint")
    monkeypatch.setattr(inference, "CHECKPOINT", checkpoint)
    monkeypatch.setattr(inference, "API_TOKEN", "test-secret")
    response = TestClient(inference.app).post(
        "/generate", json={"prompt": "A paper boat on a lake"}
    )
    assert response.status_code == 401


def test_generate_returns_rendered_gif_and_cleans_up(monkeypatch, tmp_path):
    checkpoint = tmp_path / "pilot.pt"
    checkpoint.write_bytes(b"test-checkpoint")
    monkeypatch.setattr(inference, "CHECKPOINT", checkpoint)
    monkeypatch.setattr(inference, "API_TOKEN", "test-secret")

    def fake_render(checkpoint_path, prompt, output_path, fps=8):
        assert checkpoint_path == checkpoint
        assert prompt == "A paper boat on a lake"
        assert fps == 8
        Path(output_path).write_bytes(b"GIF89a" + b"x" * 256)

    monkeypatch.setattr(inference, "render_prompt", fake_render)
    response = TestClient(inference.app).post(
        "/generate",
        headers={"Authorization": "Bearer test-secret"},
        json={"prompt": "A paper boat on a lake", "fps": 8, "format": "gif"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/gif")
    assert response.content.startswith(b"GIF89a")


def test_generate_rejects_invalid_fps(monkeypatch):
    monkeypatch.setattr(inference, "API_TOKEN", "test-secret")
    response = TestClient(inference.app).post(
        "/generate",
        headers={"Authorization": "Bearer test-secret"},
        json={"prompt": "A paper boat on a lake", "fps": 99},
    )
    assert response.status_code == 422
