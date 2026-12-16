from fastapi.testclient import TestClient

from churn.api.main import app

client = TestClient(app)


def test_middleware_generates_request_id_when_header_is_missing():
    response = client.get("/health")
    assert response.status_code == 200
    assert len(response.headers["X-Request-ID"]) == 12


def test_middleware_echoes_request_id_and_reports_process_time():
    response = client.get("/health", headers={"X-Request-ID": "trace-xyz"})
    assert response.headers["X-Request-ID"] == "trace-xyz"
    assert float(response.headers["X-Process-Time-Ms"]) >= 0.0
