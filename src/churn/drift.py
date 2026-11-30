"""Detecção estatística de drift (PSI), persistência de predições e qualidade online.

Fecha o ciclo de monitoramento em produção:
1. Reference profile salvo no treino (`models/reference_profile.json`) com bins/proporções;
2. `PredictionStore` (SQLite WAL) gravando cada inferência com `prediction_id`;
3. Cálculo de PSI (Score Drift e Data Drift) contra o baseline do treino;
4. Recebimento de rótulos reais (`actual_churn`) via feedback para medir ROC-AUC,
   PR-AUC, Recall, Precision, F1 e Brier Score reais ao longo do tempo.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics

from churn import config

SCORE_EDGES = [round(x, 2) for x in np.linspace(0.0, 1.0, 11).tolist()]
NUMERIC_DRIFT_BINS: dict[str, list[float]] = {
    "tenure": [0.0, 6.0, 12.0, 24.0, 36.0, 48.0, 60.0, 72.0],
    "MonthlyCharges": [0.0, 30.0, 50.0, 70.0, 85.0, 100.0, 130.0],
}
CATEGORICAL_DRIFT_FEATURES = ("Contract", "InternetService", "PaymentMethod")

MIN_DRIFT_SAMPLES = 10
MIN_QUALITY_SAMPLES = 10


def psi_status(psi: float) -> str:
    """Classifica severidade do PSI segundo limiares padrão de mercado."""
    if psi >= 0.25:
        return "crítico"
    if psi >= 0.10:
        return "atenção"
    return "estável"


def compute_psi(
    expected_proportions: list[float] | np.ndarray,
    actual_proportions: list[float] | np.ndarray,
    eps: float = 1e-4,
) -> float:
    """Calcula o Population Stability Index (PSI) entre duas distribuições discretizadas."""
    expected = np.asarray(expected_proportions, dtype=float)
    actual = np.asarray(actual_proportions, dtype=float)
    if expected.size == 0 or expected.size != actual.size:
        return 0.0
    expected = np.clip(expected, eps, None)
    actual = np.clip(actual, eps, None)
    expected = expected / expected.sum()
    actual = actual / actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _numeric_proportions(values: np.ndarray, edges: list[float]) -> list[float]:
    clipped = np.clip(np.asarray(values, dtype=float), edges[0], edges[-1])
    counts, _ = np.histogram(clipped, bins=edges)
    total = counts.sum()
    if total == 0:
        return [0.0] * len(counts)
    return [round(float(c / total), 6) for c in counts]


def _categorical_proportions(values: pd.Series, categories: list[str]) -> list[float]:
    total = len(values)
    if total == 0:
        return [0.0] * len(categories)
    counts = values.astype(str).value_counts()
    return [round(float(counts.get(cat, 0) / total), 6) for cat in categories]


def build_reference_profile(
    X_train: pd.DataFrame,
    oof_proba: np.ndarray,
    champion_model: str,
    threshold: float,
) -> dict[str, Any]:
    """Extrai o perfil estatístico de referência do treino para comparação em produção."""
    numeric_profiles: dict[str, dict[str, Any]] = {}
    for col, edges in NUMERIC_DRIFT_BINS.items():
        if col in X_train.columns:
            numeric_profiles[col] = {
                "edges": edges,
                "proportions": _numeric_proportions(X_train[col].to_numpy(dtype=float), edges),
                "median": round(float(X_train[col].median()), 4),
            }

    categorical_profiles: dict[str, dict[str, Any]] = {}
    for col in CATEGORICAL_DRIFT_FEATURES:
        if col in X_train.columns:
            cats = sorted(X_train[col].astype(str).unique().tolist())
            categorical_profiles[col] = {
                "categories": cats,
                "proportions": _categorical_proportions(X_train[col], cats),
            }

    return {
        "champion_model": champion_model,
        "threshold": round(float(threshold), 4),
        "n_train": len(X_train),
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "score": {
            "edges": SCORE_EDGES,
            "proportions": _numeric_proportions(oof_proba, SCORE_EDGES),
            "mean": round(float(np.mean(oof_proba)), 4),
        },
        "numeric_features": numeric_profiles,
        "categorical_features": categorical_profiles,
    }


def save_reference_profile(
    profile: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """Persiste o perfil de referência em JSON."""
    target = path or config.REFERENCE_PROFILE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def load_reference_profile(path: Path | None = None) -> dict[str, Any] | None:
    """Carrega o perfil de referência do disco (retorna None se ausente)."""
    target = path or config.REFERENCE_PROFILE_PATH
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


class PredictionStore:
    """Armazenamento durável em SQLite (WAL) para predições e feedback de ground truth."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = db_path or config.PREDICTION_STORE_PATH
        self._lock = threading.Lock()
        self._initialized = False

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        if not self._initialized:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    churn_probability REAL NOT NULL,
                    churn_prediction INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    tenure REAL,
                    monthly_charges REAL,
                    contract TEXT,
                    internet_service TEXT,
                    payment_method TEXT,
                    actual_churn INTEGER,
                    feedback_at TEXT,
                    is_control INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_created "
                "ON predictions (created_at DESC)"
            )
            conn.commit()
            self._initialized = True
        return conn

    def record_prediction(
        self,
        prediction_id: str,
        model_name: str,
        threshold: float,
        churn_probability: float,
        churn_prediction: bool,
        risk_level: str,
        features: dict[str, Any],
    ) -> None:
        """Persiste uma inferência servida pela API."""
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO predictions (
                    prediction_id, created_at, model_name, threshold,
                    churn_probability, churn_prediction, risk_level,
                    tenure, monthly_charges, contract, internet_service, payment_method
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    now,
                    model_name,
                    float(threshold),
                    float(churn_probability),
                    int(bool(churn_prediction)),
                    risk_level,
                    float(features.get("tenure", 0.0)),
                    float(features.get("MonthlyCharges", 0.0)),
                    str(features.get("Contract", "")),
                    str(features.get("InternetService", "")),
                    str(features.get("PaymentMethod", "")),
                ),
            )
            conn.commit()

    def record_feedback(
        self,
        prediction_id: str,
        actual_churn: bool,
        is_control: bool = False,
    ) -> bool:
        """Associa o rótulo real (delayed ground truth) a uma predição já registrada."""
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE predictions
                SET actual_churn = ?, feedback_at = ?, is_control = ?
                WHERE prediction_id = ?
                """,
                (int(bool(actual_churn)), now, int(bool(is_control)), prediction_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def clear(self) -> None:
        """Limpa todas as linhas registradas (útil em testes)."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM predictions")
            conn.commit()

    def compute_snapshot(
        self,
        reference_profile: dict[str, Any] | None,
        window_size: int = 1000,
    ) -> dict[str, Any]:
        """Calcula PSI (Score + Data Drift) e métricas reais de qualidade online."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT churn_probability, churn_prediction, tenure, monthly_charges,
                       contract, internet_service, payment_method, actual_churn, is_control
                FROM predictions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (window_size,),
            ).fetchall()

        n_predictions = len(rows)
        score_psi: float | None = None
        score_status = "aguardando_amostras"
        feature_psi: dict[str, dict[str, Any]] = {}

        if reference_profile and n_predictions >= MIN_DRIFT_SAMPLES:
            probas = np.array([r["churn_probability"] for r in rows], dtype=float)
            ref_score = reference_profile["score"]
            actual_score_props = _numeric_proportions(probas, ref_score["edges"])
            score_psi = round(compute_psi(ref_score["proportions"], actual_score_props), 4)
            score_status = psi_status(score_psi)

            col_map = {
                "tenure": "tenure",
                "MonthlyCharges": "monthly_charges",
                "Contract": "contract",
                "InternetService": "internet_service",
                "PaymentMethod": "payment_method",
            }
            for feat, spec in reference_profile.get("numeric_features", {}).items():
                vals = np.array([r[col_map[feat]] for r in rows], dtype=float)
                actual_props = _numeric_proportions(vals, spec["edges"])
                val = round(compute_psi(spec["proportions"], actual_props), 4)
                feature_psi[feat] = {"psi": val, "status": psi_status(val)}

            for feat, spec in reference_profile.get("categorical_features", {}).items():
                series = pd.Series([r[col_map[feat]] for r in rows])
                actual_props = _categorical_proportions(series, spec["categories"])
                val = round(compute_psi(spec["proportions"], actual_props), 4)
                feature_psi[feat] = {"psi": val, "status": psi_status(val)}

        labeled_rows = [r for r in rows if r["actual_churn"] is not None]
        n_labeled = len(labeled_rows)
        online_quality: dict[str, Any] = {
            "labeled_count": n_labeled,
            "control_count": sum(1 for r in labeled_rows if r["is_control"]),
            "status": "aguardando_feedback",
            "metrics": {},
        }

        if n_labeled >= MIN_QUALITY_SAMPLES:
            y_true = np.array([r["actual_churn"] for r in labeled_rows], dtype=int)
            y_pred = np.array([r["churn_prediction"] for r in labeled_rows], dtype=int)
            y_proba = np.array([r["churn_probability"] for r in labeled_rows], dtype=float)

            online_metrics: dict[str, float] = {
                "actual_churn_rate": round(float(y_true.mean()), 4),
                "accuracy": round(float(metrics.accuracy_score(y_true, y_pred)), 4),
                "precision": round(
                    float(metrics.precision_score(y_true, y_pred, zero_division=0)), 4
                ),
                "recall": round(float(metrics.recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(metrics.f1_score(y_true, y_pred, zero_division=0)), 4),
                "brier_score": round(float(metrics.brier_score_loss(y_true, y_proba)), 4),
            }
            if len(np.unique(y_true)) == 2:
                online_metrics["roc_auc"] = round(
                    float(metrics.roc_auc_score(y_true, y_proba)), 4
                )
                online_metrics["pr_auc"] = round(
                    float(metrics.average_precision_score(y_true, y_proba)), 4
                )

            roc = online_metrics.get("roc_auc")
            status = "saudável"
            if roc is not None and roc < 0.78:
                status = "degradado"
            elif online_metrics["recall"] < 0.60:
                status = "atenção"

            online_quality["status"] = status
            online_quality["metrics"] = online_metrics

        overall_drift = "estável"
        all_statuses = [score_status, *[item["status"] for item in feature_psi.values()]]
        if "crítico" in all_statuses:
            overall_drift = "crítico"
        elif "atenção" in all_statuses:
            overall_drift = "atenção"
        elif score_psi is None:
            overall_drift = "aguardando_amostras"

        return {
            "window_size": window_size,
            "predictions_in_window": n_predictions,
            "reference_loaded": reference_profile is not None,
            "overall_drift_status": overall_drift,
            "score_drift": {"psi": score_psi, "status": score_status},
            "feature_drift": feature_psi,
            "online_quality": online_quality,
        }
