"""
Flask route smoke tests.

These exercise the app without a real webcam attached -- /api/start is
expected to fail gracefully (503 + friendly error) in that environment,
which is itself the behaviour the "handle camera permission/access errors"
requirement asks for.
"""

import pytest

from backend.app import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as client:
        yield client


def test_index_page_loads(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Visage" in resp.data


def test_status_when_camera_off(client):
    resp = client.get("/api/status")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["running"] is False
    assert data["faces"] == []
    assert "emotion_counts" in data


def test_video_feed_returns_no_content_when_off(client):
    resp = client.get("/video_feed")
    assert resp.status_code == 204


def test_reset_endpoint_ok_even_when_camera_off(client):
    resp = client.post("/api/reset")
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True


def test_start_without_hardware_fails_gracefully(client):
    """In a CI/sandboxed environment with no webcam device, /api/start
    should return a clear error instead of crashing the server."""
    resp = client.post("/api/start")
    assert resp.status_code in (200, 503)
    data = resp.get_json()
    if resp.status_code == 503:
        assert data["ok"] is False
        assert "error" in data and len(data["error"]) > 0
