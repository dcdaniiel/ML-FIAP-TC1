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
PAYLOAD_BYTES_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
TENURE_BUCKETS = (0, 3, 6, 12, 24, 36, 48, 60, 72)
MONTHLY_CHARGES_BUCKETS = (20, 35, 50, 65, 80, 95, 110, 130)

# --- Camada FastAPI / HTTP (RED + Saturação) ---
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
HTTP_REQUESTS_IN_PROGRESS = Gauge(
    "churn_http_requests_in_progress",
    "Requisições HTTP em processamento simultâneo (saturação).",
    ["method", "path"],
)
HTTP_REQUEST_SIZE_BYTES = Histogram(
    "churn_http_request_size_bytes",
    "Tamanho do corpo das requisições HTTP em bytes.",
    ["path"],
    buckets=PAYLOAD_BYTES_BUCKETS,
)
HTTP_RESPONSE_SIZE_BYTES = Histogram(
    "churn_http_response_size_bytes",
    "Tamanho do corpo das respostas HTTP em bytes.",
    ["path"],
    buckets=PAYLOAD_BYTES_BUCKETS,
)

# --- Camada ML (Inferência, Saúde do Modelo, Score Drift e Data Drift) ---
MODEL_LOADED_GAUGE = Gauge(
    "churn_model_loaded",
    "Indica se o modelo campeão está carregado em memória (1 = sim, 0 = não).",
)
MODEL_LOAD_DURATION_SECONDS = Gauge(
    "churn_model_load_duration_seconds",
    "Tempo gasto no último carregamento do modelo campeão em segundos.",
)
MODEL_INFO_GAUGE = Gauge(
    "churn_model_info",
    "Metadados estáticos do modelo campeão carregado.",
    ["model_name", "model_class", "model_version", "threshold"],
)
MODEL_OFFLINE_METRIC = Gauge(
    "churn_offline_metric",
    "Métricas de referência offline (CV e teste) do modelo campeão.",
    ["model_name", "split", "metric"],
)
MODEL_ERRORS_TOTAL = Counter(
    "churn_model_errors_total",
    "Total de erros operacionais na carga ou inferência do modelo.",
    ["error_type"],
)
INFERENCE_DURATION_SECONDS = Histogram(
    "churn_inference_duration_seconds",
    "Latência pura da inferência do modelo (predict_proba) em segundos.",
    ["model_name"],
    buckets=LATENCY_BUCKETS_SECONDS,
)
PREDICTIONS_TOTAL = Counter(
    "churn_predictions_total",
    "Total de predições de churn servidas por faixa de risco e classe.",
    ["risk_level", "prediction", "model_name"],
)
PREDICTION_PROBABILITY = Histogram(
    "churn_prediction_probability",
    "Distribuição das probabilidades de churn servidas (monitoramento de score drift).",
    buckets=PROBABILITY_BUCKETS,
)
INPUT_TENURE_MONTHS = Histogram(
    "churn_input_feature_tenure_months",
    "Distribuição de tenure (meses) recebida em produção (monitoramento de data drift).",
    buckets=TENURE_BUCKETS,
)
INPUT_MONTHLY_CHARGES = Histogram(
    "churn_input_feature_monthly_charges",
    "Distribuição de MonthlyCharges recebida em produção (monitoramento de data drift).",
    buckets=MONTHLY_CHARGES_BUCKETS,
)
INPUT_CONTRACT_TOTAL = Counter(
    "churn_input_contract_total",
    "Contagem de tipos de contrato recebidos em produção (top-1 feature de drift).",
    ["contract"],
)
INPUT_INTERNET_SERVICE_TOTAL = Counter(
    "churn_input_internet_service_total",
    "Contagem de serviços de internet recebidos em produção (top-2 feature de drift).",
    ["internet_service"],
)
SCORE_PSI_GAUGE = Gauge(
    "churn_score_psi",
    "Population Stability Index (PSI) da probabilidade de churn vs. baseline do treino.",
)
FEATURE_PSI_GAUGE = Gauge(
    "churn_feature_psi",
    "Population Stability Index (PSI) de data drift por feature vs. baseline do treino.",
    ["feature"],
)
ONLINE_QUALITY_GAUGE = Gauge(
    "churn_online_quality_metric",
    "Métricas reais de qualidade em produção calculadas sobre rótulos recebidos via feedback.",
    ["metric"],
)
LABELED_PREDICTIONS_GAUGE = Gauge(
    "churn_labeled_predictions_total",
    "Quantidade de predições na janela atual com rótulo real (ground truth) confirmado.",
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


def observe_http_request(
    method: str,
    path: str,
    status_code: int,
    duration_seconds: float,
    request_size_bytes: int | None = None,
    response_size_bytes: int | None = None,
) -> None:
    """Atualiza métricas Prometheus e janela em memória para uma requisição HTTP."""
    HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status_code=str(status_code)).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(duration_seconds)
    if request_size_bytes is not None and request_size_bytes >= 0:
        HTTP_REQUEST_SIZE_BYTES.labels(path=path).observe(request_size_bytes)
    if response_size_bytes is not None and response_size_bytes >= 0:
        HTTP_RESPONSE_SIZE_BYTES.labels(path=path).observe(response_size_bytes)
    tracker.record_request(path=path, status_code=status_code, duration_ms=duration_seconds * 1000)


def observe_model_loaded(
    metadata: dict[str, Any],
    model_version: str,
    load_seconds: float,
) -> None:
    """Publica estado do modelo, tempo de carga e métricas offline de referência."""
    model_name = str(metadata.get("champion_model", "unknown"))
    model_class = str(metadata.get("model_class", "unknown"))
    threshold = float(metadata.get("optimal_threshold", config.DEFAULT_THRESHOLD))

    MODEL_LOADED_GAUGE.set(1)
    MODEL_LOAD_DURATION_SECONDS.set(load_seconds)
    MODEL_INFO_GAUGE.labels(
        model_name=model_name,
        model_class=model_class,
        model_version=model_version,
        threshold=f"{threshold:.2f}",
    ).set(1)
    MODEL_OFFLINE_METRIC.labels(model_name=model_name, split="config", metric="threshold").set(
        threshold
    )

    for split_key, split_label in (
        ("cv_metrics", "cv"),
        ("test_metrics_optimal_threshold", "test_optimal"),
    ):
        metrics_map = metadata.get(split_key)
        if isinstance(metrics_map, dict):
            for metric_name, value in metrics_map.items():
                if isinstance(value, (int, float)):
                    MODEL_OFFLINE_METRIC.labels(
                        model_name=model_name, split=split_label, metric=metric_name
                    ).set(float(value))


def observe_prediction(
    probability: float,
    prediction: bool,
    risk_level: str,
    model_name: str,
    inference_seconds: float | None = None,
    features: dict[str, Any] | None = None,
) -> None:
    """Atualiza métricas Prometheus de inferência, score drift e data drift."""
    PREDICTIONS_TOTAL.labels(
        risk_level=risk_level,
        prediction=str(prediction).lower(),
        model_name=model_name,
    ).inc()
    PREDICTION_PROBABILITY.observe(probability)
    if inference_seconds is not None and inference_seconds >= 0:
        INFERENCE_DURATION_SECONDS.labels(model_name=model_name).observe(inference_seconds)
    if features:
        if "tenure" in features:
            INPUT_TENURE_MONTHS.observe(float(features["tenure"]))
        if "MonthlyCharges" in features:
            INPUT_MONTHLY_CHARGES.observe(float(features["MonthlyCharges"]))
        if "Contract" in features:
            INPUT_CONTRACT_TOTAL.labels(contract=str(features["Contract"])).inc()
        if "InternetService" in features:
            INPUT_INTERNET_SERVICE_TOTAL.labels(
                internet_service=str(features["InternetService"])
            ).inc()
    tracker.record_prediction(risk_level=risk_level, churn_prediction=prediction)


def observe_drift_and_quality(snapshot: dict[str, Any]) -> None:
    """Atualiza os Gauges Prometheus de PSI (drift) e qualidade real online."""
    score_psi = snapshot.get("score_drift", {}).get("psi")
    if isinstance(score_psi, (int, float)):
        SCORE_PSI_GAUGE.set(float(score_psi))

    for feature, info in snapshot.get("feature_drift", {}).items():
        psi_val = info.get("psi")
        if isinstance(psi_val, (int, float)):
            FEATURE_PSI_GAUGE.labels(feature=feature).set(float(psi_val))

    quality = snapshot.get("online_quality", {})
    labeled_count = quality.get("labeled_count", 0)
    LABELED_PREDICTIONS_GAUGE.set(float(labeled_count))
    for metric_name, value in quality.get("metrics", {}).items():
        if isinstance(value, (int, float)):
            ONLINE_QUALITY_GAUGE.labels(metric=metric_name).set(float(value))


def prometheus_payload() -> tuple[bytes, str]:
    """Serializa todas as métricas registradas no formato de exposição Prometheus."""
    return generate_latest(), CONTENT_TYPE_LATEST
