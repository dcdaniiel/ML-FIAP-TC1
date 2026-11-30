import numpy as np
import pytest

from churn.data import clean, split
from churn.drift import PredictionStore, build_reference_profile, compute_psi, psi_status


def test_compute_psi_distinguishes_stable_and_drifted():
    expected = [0.2, 0.3, 0.3, 0.2]
    assert compute_psi(expected, expected) == pytest.approx(0.0, abs=1e-6)
    assert psi_status(0.02) == "estável"
    assert psi_status(0.15) == "atenção"

    shifted = [0.01, 0.04, 0.15, 0.80]
    psi = compute_psi(expected, shifted)
    assert psi >= 0.25
    assert psi_status(psi) == "crítico"


def test_prediction_store_computes_psi_and_online_quality(raw_df, tmp_path):
    X_train, _, y_train, _ = split(clean(raw_df))
    oof_proba = np.where(y_train == 1, 0.72, 0.18)
    reference = build_reference_profile(X_train, oof_proba, "random_forest", 0.35)

    store = PredictionStore(tmp_path / "predictions.db")
    for idx in range(20):
        is_churn = idx % 2 == 0
        prob = 0.82 if is_churn else 0.12
        pid = f"pred-{idx:04d}"
        store.record_prediction(
            prediction_id=pid,
            model_name="random_forest",
            threshold=0.35,
            churn_probability=prob,
            churn_prediction=prob >= 0.35,
            risk_level="alto" if is_churn else "baixo",
            features={
                "tenure": 3 if is_churn else 50,
                "MonthlyCharges": 95.0 if is_churn else 45.0,
                "Contract": "Month-to-month" if is_churn else "Two year",
                "InternetService": "Fiber optic" if is_churn else "DSL",
                "PaymentMethod": "Electronic check",
            },
        )
        assert store.record_feedback(pid, actual_churn=is_churn, is_control=True) is True

    assert store.record_feedback("pred-inexistente", actual_churn=True) is False

    snap = store.compute_snapshot(reference_profile=reference)
    assert snap["predictions_in_window"] == 20
    assert snap["score_drift"]["psi"] is not None
    assert "Contract" in snap["feature_drift"]
    assert snap["online_quality"]["labeled_count"] == 20
    assert snap["online_quality"]["control_count"] == 20
    assert snap["online_quality"]["metrics"]["roc_auc"] == pytest.approx(1.0)
    assert snap["online_quality"]["metrics"]["recall"] == pytest.approx(1.0)
    assert snap["online_quality"]["status"] == "saudável"
