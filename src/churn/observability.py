"""Observabilidade de produção: logs estruturados em JSON, percentis de latência e Prometheus."""

from __future__ import annotations

import json
import logging
import sys
import threading
from collections import Counter as PyCounter
from collections import deque
from datetime import UTC, datetime
from typing import Any

import numpy as np
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from churn import config

LATENCY_BUCKETS_SECONDS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5)
PROBABILITY_BUCKETS = (0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

HTTP_REQUESTS_TOTAL = Counter(
    "churn_http_requests_total",
    "Total de requisições HTTP recebidas pela API.",
    ["method", "path", "status_code"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "churn_http_request_duration_seconds",
    "Latência das requisições HTTP em segundos (base para p50, p80, p95 e p99).",
    ["method", "path"],
    buckets=LATENCY_BUCKETS_SECONDS,
)
PREDICTIONS_TOTAL = Counter(
    "churn_predictions_total",
    "Total de predições de churn servidas por faixa de risco e classe.",
    ["risk_level", "prediction", "model_name"],
)
PREDICTION_PROBABILITY = Histogram(
    "churn_prediction_probability",
    "Distribuição das probabilidades de churn servidas (monitoramento de drift).",
    buckets=PROBABILITY_BUCKETS,
)
MODEL_LOADED_GAUGE = Gauge(
    "churn_model_loaded",
    "Indica se o modelo campeão está carregado em memória (1 = sim, 0 = não).",
)
MODEL_ERRORS_TOTAL = Counter(
    "churn_model_errors_total",
    "Total de erros operacionais na carga ou inferência do modelo.",
    ["error_type"],
)


class JsonFormatter(logging.Formatter):
    """Formata registros de log como uma linha JSON por evento (compatível com Docker/Loki)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        extra = getattr(record, "structured", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configura o logger estruturado do pacote `churn` apontando para stdout."""
    resolved_level = (level or config.LOG_LEVEL).upper()
    logger = logging.getLogger("churn")
    logger.setLevel(getattr(logging, resolved_level, logging.INFO))
    logger.propagate = False

    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.handlers.clear()
        logger.addHandler(handler)
    return logger


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    """Emite um evento estruturado com campos consultáveis sem misturar texto livre."""
    logger.log(level, event, extra={"structured": fields})


class LatencyTracker:
    """Mantém janela deslizante em memória para consulta rápida de p50, p80, p95 e p99."""

    def __init__(self, max_samples: int = 10_000) -> None:
        self._lock = threading.Lock()
        self._latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._predict_latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._total_requests = 0
        self._error_requests = 0
        self._status_counts: PyCounter[str] = PyCounter()
        self._risk_counts: PyCounter[str] = PyCounter()
        self._churn_positive_count = 0
        self._predictions_count = 0

    def record_request(self, path: str, status_code: int, duration_ms: float) -> None:
        """Registra latência e status de uma requisição HTTP."""
        with self._lock:
            self._total_requests += 1
            if status_code >= 400:
                self._error_requests += 1
            self._status_counts[str(status_code)] += 1
            self._latencies_ms.append(duration_ms)
            if path == "/predict":
                self._predict_latencies_ms.append(duration_ms)

    def record_prediction(self, risk_level: str, churn_prediction: bool) -> None:
        """Registra estatísticas agregadas de predições servidas."""
        with self._lock:
            self._predictions_count += 1
            self._risk_counts[risk_level] += 1
            if churn_prediction:
                self._churn_positive_count += 1

    def reset(self) -> None:
        """Limpa a janela em memória (útil para testes)."""
        with self._lock:
            self._latencies_ms.clear()
            self._predict_latencies_ms.clear()
            self._total_requests = 0
            self._error_requests = 0
            self._status_counts.clear()
            self._risk_counts.clear()
            self._churn_positive_count = 0
            self._predictions_count = 0

    @staticmethod
    def _percentiles(samples: list[float]) -> dict[str, float]:
        if not samples:
            return {"avg_ms": 0.0, "p50_ms": 0.0, "p80_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        arr = np.asarray(samples, dtype=float)
        p50, p80, p95, p99 = np.percentile(arr, [50, 80, 95, 99])
        return {
            "avg_ms": round(float(arr.mean()), 3),
            "p50_ms": round(float(p50), 3),
            "p80_ms": round(float(p80), 3),
            "p95_ms": round(float(p95), 3),
            "p99_ms": round(float(p99), 3),
        }

    def snapshot(self) -> dict[str, Any]:
        """Retorna resumo atual de latência (p50/p80/p95/p99), erros e predições."""
        with self._lock:
            total = self._total_requests
            errors = self._error_requests
            preds = self._predictions_count
            return {
                "total_requests": total,
                "error_requests": errors,
                "error_rate": round(errors / total, 4) if total else 0.0,
                "status_counts": dict(self._status_counts),
                "latency_all_routes": self._percentiles(list(self._latencies_ms)),
                "latency_predict": self._percentiles(list(self._predict_latencies_ms)),
                "predictions": {
                    "total": preds,
                    "predicted_churn_rate": round(self._churn_positive_count / preds, 4)
                    if preds
                    else 0.0,
                    "by_risk_level": dict(self._risk_counts),
                },
            }


tracker = LatencyTracker()


def observe_http_request(method: str, path: str, status_code: int, duration_seconds: float) -> None:
    """Atualiza métricas Prometheus e janela em memória para uma requisição HTTP."""
    HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status_code=str(status_code)).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(duration_seconds)
    tracker.record_request(path=path, status_code=status_code, duration_ms=duration_seconds * 1000)


def observe_prediction(
    probability: float,
    prediction: bool,
    risk_level: str,
    model_name: str,
) -> None:
    """Atualiza métricas Prometheus e agregados de negócio para uma inferência."""
    PREDICTIONS_TOTAL.labels(
        risk_level=risk_level,
        prediction=str(prediction).lower(),
        model_name=model_name,
    ).inc()
    PREDICTION_PROBABILITY.observe(probability)
    tracker.record_prediction(risk_level=risk_level, churn_prediction=prediction)


def prometheus_payload() -> tuple[bytes, str]:
    """Serializa todas as métricas registradas no formato de exposição Prometheus."""
    return generate_latest(), CONTENT_TYPE_LATEST
