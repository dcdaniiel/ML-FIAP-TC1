import pytest

from churn.evaluate import compute_metrics, find_best_threshold


def test_compute_metrics_uses_threshold():
    y_true = [1, 1, 0, 0]
    y_proba = [0.9, 0.4, 0.3, 0.1]

    default = compute_metrics(y_true, y_proba)
    assert default["recall"] == pytest.approx(0.5)
    assert default["precision"] == pytest.approx(1.0)
    assert default["roc_auc"] == pytest.approx(1.0)

    low = compute_metrics(y_true, y_proba, threshold=0.35)
    assert low["recall"] == pytest.approx(1.0)


def test_find_best_threshold_improves_f1():
    y_true = [1, 1, 1, 0, 0, 0]
    y_proba = [0.7, 0.38, 0.36, 0.2, 0.15, 0.05]

    threshold, score = find_best_threshold(y_true, y_proba)
    assert 0.2 <= threshold <= 0.36
    assert score == pytest.approx(1.0)
