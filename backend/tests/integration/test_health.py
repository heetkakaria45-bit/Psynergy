"""Integration test for the baseline FastAPI health endpoint."""

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint_returns_ok() -> None:
    """Verify GET /api/v1/health returns HTTP 200 with expected structure."""
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "PSYNERGY AI"
    assert "environment" in payload
    assert "timestamp" in payload
