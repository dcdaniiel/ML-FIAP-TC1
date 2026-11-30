"""Auditoria de governança e equidade (fairness) com Fairlearn.

Avalia disparidades do modelo campeão entre subgrupos sensíveis (`gender` e
`SeniorCitizen`) no conjunto de teste usando `MetricFrame`, paridade demográfica,
equalized odds e equal opportunity (diferença de recall/TPR).

Uso: `uv run churn-fairness`
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    demographic_parity_ratio,
    equal_opportunity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score, precision_score

from churn import config
from churn.data import clean, load_raw, split
from churn.predict import load_metadata, load_model

SENSITIVE_ATTRIBUTES: dict[str, dict[Any, str]] = {
    "gender": {"Female": "Female", "Male": "Male"},
    "SeniorCitizen": {0: "Não idoso (0)", 1: "Idoso (1)"},
}

# Limiar de alerta de governança para diferença de Equal Opportunity (recall entre grupos)
EQUAL_OPPORTUNITY_TOLERANCE = 0.10


def _precision_safe(y_true, y_pred) -> float:
    return float(precision_score(y_true, y_pred, zero_division=0))


def evaluate_group_fairness(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    sensitive_feature: pd.Series | np.ndarray,
    tolerance: float = EQUAL_OPPORTUNITY_TOLERANCE,
) -> dict[str, Any]:
    """Calcula métricas desagregadas por subgrupo e indicadores Fairlearn."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    sf_series = pd.Series(sensitive_feature).reset_index(drop=True)

    metrics_map = {
        "count": count,
        "base_churn_rate": lambda yt, _yp: float(np.mean(yt)),
        "selection_rate": selection_rate,
        "recall_tpr": true_positive_rate,
        "fpr": false_positive_rate,
        "precision": _precision_safe,
        "accuracy": accuracy_score,
    }
    frame = MetricFrame(
        metrics=metrics_map,
        y_true=y_true_arr,
        y_pred=y_pred_arr,
        sensitive_features=sf_series,
    )

    by_group: dict[str, dict[str, float | int]] = {}
    for group_name, row in frame.by_group.iterrows():
        by_group[str(group_name)] = {
            "count": int(row["count"]),
            "base_churn_rate": round(float(row["base_churn_rate"]), 4),
            "selection_rate": round(float(row["selection_rate"]), 4),
            "recall_tpr": round(float(row["recall_tpr"]), 4),
            "fpr": round(float(row["fpr"]), 4),
            "precision": round(float(row["precision"]), 4),
            "accuracy": round(float(row["accuracy"]), 4),
        }

    dp_diff = float(
        demographic_parity_difference(y_true_arr, y_pred_arr, sensitive_features=sf_series)
    )
    dp_ratio = float(
        demographic_parity_ratio(y_true_arr, y_pred_arr, sensitive_features=sf_series)
    )
    eo_diff = float(
        equalized_odds_difference(y_true_arr, y_pred_arr, sensitive_features=sf_series)
    )
    eopp_diff = float(
        equal_opportunity_difference(y_true_arr, y_pred_arr, sensitive_features=sf_series)
    )

    return {
        "overall": {
            "count": int(frame.overall["count"]),
            "base_churn_rate": round(float(frame.overall["base_churn_rate"]), 4),
            "selection_rate": round(float(frame.overall["selection_rate"]), 4),
            "recall_tpr": round(float(frame.overall["recall_tpr"]), 4),
            "fpr": round(float(frame.overall["fpr"]), 4),
            "precision": round(float(frame.overall["precision"]), 4),
            "accuracy": round(float(frame.overall["accuracy"]), 4),
        },
        "by_group": by_group,
        "disparities": {
            "demographic_parity_difference": round(dp_diff, 4),
            "demographic_parity_ratio": round(dp_ratio, 4),
            "equalized_odds_difference": round(eo_diff, 4),
            "equal_opportunity_difference": round(eopp_diff, 4),
        },
        "equal_opportunity_within_tolerance": bool(abs(eopp_diff) <= tolerance),
        "tolerance": tolerance,
    }


def run_fairness_audit(
    model_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Executa auditoria Fairlearn do modelo campeão no conjunto de teste e salva JSON."""
    model = load_model(model_path or config.MODEL_PATH)
    metadata_path = (model_path or config.MODEL_PATH).with_name("metadata.json")
    metadata = load_metadata(metadata_path)
    threshold = float(metadata.get("optimal_threshold", config.DEFAULT_THRESHOLD))

    df = clean(load_raw())
    _, X_test, _, y_test = split(df)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    attributes_report: dict[str, Any] = {}
    for col, label_map in SENSITIVE_ATTRIBUTES.items():
        labels = X_test[col].map(label_map).fillna(X_test[col].astype(str))
        attributes_report[col] = evaluate_group_fairness(y_test, y_pred, labels)

    report = {
        "champion_model": str(metadata.get("champion_model", "unknown")),
        "model_class": str(metadata.get("model_class", type(model.named_steps["model"]).__name__)),
        "threshold": threshold,
        "evaluation_split": "test",
        "n_samples": len(X_test),
        "audited_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "attributes": attributes_report,
    }

    target_path = output_path or config.FAIRNESS_REPORT_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    target_path.write_text(serialized, encoding="utf-8")
    return report


def main() -> None:
    """Entry point `churn-fairness`."""
    report = run_fairness_audit()
    print(
        f"\nAuditoria Fairlearn — Modelo: {report['champion_model']} "
        f"(corte {report['threshold']:.2f}, n={report['n_samples']})"
    )
    for attr, data in report["attributes"].items():
        print(f"\n=== Atributo sensível: {attr} ===")
        table = pd.DataFrame(data["by_group"]).T
        print(table.to_string())
        d = data["disparities"]
        status = "OK" if data["equal_opportunity_within_tolerance"] else "ATENÇÃO"
        print(
            f"Disparidades -> DP diff: {d['demographic_parity_difference']:.4f} | "
            f"DP ratio: {d['demographic_parity_ratio']:.4f} | "
            f"Equalized Odds diff: {d['equalized_odds_difference']:.4f} | "
            f"Equal Opportunity diff: {d['equal_opportunity_difference']:.4f} [{status}]"
        )
    print(f"\nRelatório salvo em: {config.FAIRNESS_REPORT_PATH}")


if __name__ == "__main__":
    main()
