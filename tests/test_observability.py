import json
import logging

import pytest

from churn.observability import JsonFormatter, LatencyTracker, log_event


def test_latency_tracker_computes_p50_p80_p95_p99():
    local_tracker = LatencyTracker()
    for ms in range(1, 101):
        local_tracker.record_request("/predict", 200, float(ms))
    local_tracker.record_request("/predict", 503, 200.0)
    local_tracker.record_prediction("alto", True)
    local_tracker.record_prediction("baixo", False)

    snap = local_tracker.snapshot()
    assert snap["total_requests"] == 101
    assert snap["error_requests"] == 1
    assert snap["error_rate"] == pytest.approx(1 / 101, abs=1e-4)

    pct = snap["latency_predict"]
    assert pct["p50_ms"] == pytest.approx(51.0, abs=1.0)
    assert pct["p80_ms"] == pytest.approx(81.0, abs=1.0)
    assert pct["p95_ms"] == pytest.approx(96.0, abs=1.0)
    assert pct["p99_ms"] == pytest.approx(100.0, abs=1.0)
    assert pct["p50_ms"] <= pct["p80_ms"] <= pct["p95_ms"] <= pct["p99_ms"]

    assert snap["predictions"]["total"] == 2
    assert snap["predictions"]["predicted_churn_rate"] == pytest.approx(0.5)
    assert snap["predictions"]["by_risk_level"] == {"alto": 1, "baixo": 1}


def test_json_formatter_outputs_valid_structured_line():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="churn.api",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="prediction_served",
        args=(),
        exc_info=None,
    )
    record.structured = {"request_id": "abc123", "risk_level": "alto", "duration_ms": 12.4}

    parsed = json.loads(formatter.format(record))
    assert parsed["event"] == "prediction_served"
    assert parsed["level"] == "INFO"
    assert parsed["request_id"] == "abc123"
    assert parsed["risk_level"] == "alto"
    assert parsed["duration_ms"] == 12.4
    assert "ts" in parsed


def test_log_event_emits_structured_record(caplog):
    test_logger = logging.getLogger("churn.test_structured")
    test_logger.propagate = True
    with caplog.at_level(logging.WARNING, logger="churn.test_structured"):
        log_event(test_logger, logging.WARNING, "model_load_failed", model_path="/tmp/x.joblib")

    assert len(caplog.records) == 1
    assert caplog.records[0].getMessage() == "model_load_failed"
    assert caplog.records[0].structured["model_path"] == "/tmp/x.joblib"
