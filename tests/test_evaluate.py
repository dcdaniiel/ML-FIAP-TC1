import pytest

from churn.evaluate import compute_metrics


def test_compute_metrics_uses_threshold():
    y_true = [1, 1, 0, 0]
    y_proba = [0.9, 0.4, 0.3, 0.1]

    default = compute_metrics(y_true, y_proba)
    assert default["recall"] == pytest.approx(0.5)
    assert default["precision"] == pytest.approx(1.0)
    assert default["roc_auc"] == pytest.approx(1.0)

    low = compute_metrics(y_true, y_proba, threshold=0.35)
    assert low["recall"] == pytest.approx(1.0)
