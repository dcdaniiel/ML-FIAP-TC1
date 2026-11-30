from fastapi.testclient import TestClient

from churn import config
from churn.api.main import app, clear_model_cache
from churn.observability import tracker

client = TestClient(app)

HIGH_RISK_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 171.0,
}

LOW_RISK_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 65,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 64.0,
    "TotalCharges": 4160.0,
}


def test_health_returns_ok():
    clear_model_cache()
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_churn_propensity():
    clear_model_cache()
    high_resp = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    low_resp = client.post("/predict", json=LOW_RISK_CUSTOMER)

    assert high_resp.status_code == 200
    assert low_resp.status_code == 200

    high = high_resp.json()
    low = low_resp.json()

    assert 0.0 <= high["churn_probability"] <= 1.0
    assert 0.0 <= low["churn_probability"] <= 1.0
    assert high["churn_probability"] > low["churn_probability"]
    assert high["risk_level"] in {"baixo", "médio", "alto"}
    assert isinstance(high["churn_prediction"], bool)


def test_predict_rejects_invalid_payload():
    invalid = {**HIGH_RISK_CUSTOMER, "tenure": -5, "Contract": "Weekly"}
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422


def test_predict_returns_503_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.joblib")
    clear_model_cache()
    try:
        response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
        assert response.status_code == 503
        health = client.get("/health").json()
        assert health["model_loaded"] is False
        assert health["status"] == "degraded"
    finally:
        clear_model_cache()


def test_observability_headers_and_metrics_endpoints():
    clear_model_cache()
    tracker.reset()

    resp = client.post(
        "/predict",
        json=HIGH_RISK_CUSTOMER,
        headers={"X-Request-ID": "trace-demo-01"},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "trace-demo-01"
    assert float(resp.headers["X-Process-Time-Ms"]) >= 0.0

    summary = client.get("/metrics/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert body["total_requests"] >= 1
    assert body["predictions"]["total"] == 1
    for key in ("avg_ms", "p50_ms", "p80_ms", "p95_ms", "p99_ms"):
        assert key in body["latency_predict"]
        assert body["latency_predict"][key] >= 0.0

    prom = client.get("/metrics")
    assert prom.status_code == 200
    for expected_metric in (
        "churn_http_request_duration_seconds_bucket",
        "churn_http_requests_in_progress",
        "churn_http_request_size_bytes_bucket",
        "churn_http_response_size_bytes_bucket",
        "churn_inference_duration_seconds_bucket",
        "churn_model_load_duration_seconds",
        "churn_offline_metric",
        "churn_predictions_total",
        "churn_prediction_probability_bucket",
        "churn_input_feature_tenure_months_bucket",
        "churn_input_feature_monthly_charges_bucket",
        "churn_input_contract_total",
        "churn_input_internet_service_total",
    ):
        assert expected_metric in prom.text


def test_swagger_and_openapi_expose_examples():
    docs = client.get("/docs")
    assert docs.status_code == 200

    schema = client.get("/openapi.json").json()
    assert "/predict" in schema["paths"]
    assert "/metrics" in schema["paths"]
    assert "/metrics/summary" in schema["paths"]
    examples = schema["paths"]["/predict"]["post"]["requestBody"]["content"]["application/json"][
        "examples"
    ]
    assert "alto_risco" in examples
    assert "baixo_risco" in examples
