"""Carga do modelo campeão e inferência (Etapa 3)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from churn import config
from churn.features import FEATURE_COLUMNS


def load_model(path: Path | None = None) -> Pipeline:
    """Carrega o pipeline treinado (pré-processamento + modelo) do disco."""
    model_path = path or config.MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em '{model_path}'. Execute 'uv run churn-train' primeiro."
        )
    return joblib.load(model_path)


def load_metadata(path: Path | None = None) -> dict[str, Any]:
    """Lê os metadados do modelo campeão, retornando padrões seguros se ausentes."""
    metadata_path = path or config.MODEL_METADATA_PATH
    if not metadata_path.exists():
        return {
            "champion_model": "unknown",
            "optimal_threshold": config.DEFAULT_THRESHOLD,
        }
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def classify_risk(probability: float, threshold: float = config.DEFAULT_THRESHOLD) -> str:
    """Traduz a probabilidade contínua de churn em faixa operacional de risco."""
    high_cut = max(threshold + 0.25, 0.60)
    if probability >= high_cut:
        return "alto"
    if probability >= threshold:
        return "médio"
    return "baixo"


def _to_feature_frame(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
) -> pd.DataFrame:
    """Normaliza dict único, lista de dicts ou DataFrame para a ordem esperada de colunas."""
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    elif isinstance(records, Mapping):
        df = pd.DataFrame([dict(records)])
    else:
        df = pd.DataFrame([dict(item) for item in records])

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes para inferência: {missing}")

    df = df[FEATURE_COLUMNS].copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def predict_churn(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    model: Pipeline | None = None,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Calcula a probabilidade de churn e a classificação para um ou mais clientes."""
    pipeline = model if model is not None else load_model()
    if threshold is None:
        metadata = load_metadata()
        threshold = float(metadata.get("optimal_threshold", config.DEFAULT_THRESHOLD))

    features = _to_feature_frame(records)
    probabilities = pipeline.predict_proba(features)[:, 1]

    predictions: list[dict[str, Any]] = []
    for prob in probabilities:
        prob_float = float(prob)
        predictions.append(
            {
                "churn_probability": round(prob_float, 4),
                "churn_prediction": bool(prob_float >= threshold),
                "risk_level": classify_risk(prob_float, threshold),
                "threshold": round(float(threshold), 4),
            }
        )
    return predictions


def predict_one(
    record: Mapping[str, Any],
    model: Pipeline | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Atalho para inferência de um único cliente."""
    return predict_churn(record, model=model, threshold=threshold)[0]
