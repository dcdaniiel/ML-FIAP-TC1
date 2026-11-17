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
        "accuracy": metrics.accuracy_score(y_true, y_pred),
        "precision": metrics.precision_score(y_true, y_pred, zero_division=0),
        "recall": metrics.recall_score(y_true, y_pred, zero_division=0),
        "f1": metrics.f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": metrics.roc_auc_score(y_true, y_proba),
        "pr_auc": metrics.average_precision_score(y_true, y_proba),
    }
