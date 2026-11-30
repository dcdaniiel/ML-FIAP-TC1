"""Métricas de avaliação (ver `docs/metricas_de_avaliacao.md`)."""

from __future__ import annotations

import numpy as np
from sklearn import metrics

# Nomes no padrão do scikit-learn, usados na validação cruzada
CV_SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict[str, float]:
    """Calcula as métricas a partir da probabilidade de churn.

    As que dependem de corte (accuracy, precision, recall, f1) usam `threshold`;
    roc_auc e pr_auc usam a probabilidade inteira.
    """
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        "precision": float(metrics.precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(metrics.recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(metrics.f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(metrics.roc_auc_score(y_true, y_proba)),
        "pr_auc": float(metrics.average_precision_score(y_true, y_proba)),
    }


def find_best_threshold(
    y_true,
    y_proba,
    beta: float = 1.0,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """Encontra na validação o corte que maximiza F-beta (padrão F1).

    Deve ser chamado apenas sobre probabilidades out-of-fold do treino,
    nunca sobre o conjunto de teste.
    """
    y_proba = np.asarray(y_proba)
    if thresholds is None:
        thresholds = np.round(np.arange(0.15, 0.85, 0.05), 2)

    best_threshold = 0.5
    best_score = -1.0
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        score = float(metrics.fbeta_score(y_true, y_pred, beta=beta, zero_division=0))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score
