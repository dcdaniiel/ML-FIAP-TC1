"""Dependências compartilhadas da API: modelo em memória, PredictionStore e drift."""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any

from sklearn.pipeline import Pipeline

from churn import __version__, config
from churn.drift import PredictionStore, load_reference_profile
from churn.observability import (
    MODEL_ERRORS_TOTAL,
    MODEL_LOADED_GAUGE,
    configure_logging,
    log_event,
    observe_drift_and_quality,
    observe_model_loaded,
)
from churn.predict import load_metadata, load_model

logger = configure_logging()


@lru_cache(maxsize=1)
def _cached_artifacts(model_path_str: str) -> tuple[Pipeline, dict[str, Any]]:
    """Mantém o pipeline e os metadados em memória entre requisições."""
    start = time.perf_counter()
    try:
        model = load_model(config.MODEL_PATH)
        metadata = load_metadata(config.MODEL_PATH.with_name("metadata.json"))
    except FileNotFoundError as exc:
        MODEL_LOADED_GAUGE.set(0)
        MODEL_ERRORS_TOTAL.labels(error_type="model_not_found").inc()
        log_event(
            logger,
            logging.ERROR,
            "model_load_failed",
            model_path=model_path_str,
            error=str(exc),
        )
        raise

    load_seconds = time.perf_counter() - start
    load_ms = round(load_seconds * 1000, 3)
    observe_model_loaded(metadata=metadata, model_version=__version__, load_seconds=load_seconds)
    log_event(
        logger,
        logging.INFO,
        "model_loaded",
        model_path=model_path_str,
        model_name=str(metadata.get("champion_model", "unknown")),
        threshold=float(metadata.get("optimal_threshold", config.DEFAULT_THRESHOLD)),
        load_ms=load_ms,
    )
    return model, metadata


@lru_cache(maxsize=2)
def _cached_store(db_path_str: str) -> PredictionStore:
    """Mantém instância do PredictionStore por caminho de banco configurado."""
    return PredictionStore(config.PREDICTION_STORE_PATH)


def get_prediction_store() -> PredictionStore:
    """Retorna o PredictionStore configurado atualmente."""
    return _cached_store(str(config.PREDICTION_STORE_PATH))


def get_reference_profile() -> dict[str, Any] | None:
    """Carrega o perfil estatístico de referência junto ao modelo campeão."""
    return load_reference_profile(config.MODEL_PATH.with_name("reference_profile.json"))


def refresh_drift_gauges(window_size: int = 1000) -> dict[str, Any]:
    """Recalcula PSI e qualidade online e publica nos Gauges Prometheus."""
    snapshot = get_prediction_store().compute_snapshot(
        reference_profile=get_reference_profile(),
        window_size=window_size,
    )
    observe_drift_and_quality(snapshot)
    return snapshot


def get_artifacts() -> tuple[Pipeline, dict[str, Any]]:
    """Obtém o modelo e os metadados do caminho configurado atualmente."""
    return _cached_artifacts(str(config.MODEL_PATH))


def clear_model_cache() -> None:
    """Limpa os caches em memória (útil para testes ou troca de modelo)."""
    _cached_artifacts.cache_clear()
    _cached_store.cache_clear()
