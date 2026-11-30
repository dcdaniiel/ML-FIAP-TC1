import numpy as np
import pytest

from churn.fairness import evaluate_group_fairness, run_fairness_audit


def test_evaluate_group_fairness_detects_parity():
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

    result = evaluate_group_fairness(y_true, y_pred, groups, tolerance=0.10)
    assert result["disparities"]["demographic_parity_difference"] == pytest.approx(0.0)
    assert result["disparities"]["equal_opportunity_difference"] == pytest.approx(0.0)
    assert result["disparities"]["equalized_odds_difference"] == pytest.approx(0.0)
    assert result["equal_opportunity_within_tolerance"] is True
    assert set(result["by_group"].keys()) == {"A", "B"}


def test_evaluate_group_fairness_flags_disparity():
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

    result = evaluate_group_fairness(y_true, y_pred, groups, tolerance=0.10)
    assert result["disparities"]["equal_opportunity_difference"] == pytest.approx(1.0)
    assert result["equal_opportunity_within_tolerance"] is False


def test_run_fairness_audit_saves_report(tmp_path):
    output = tmp_path / "fairness_report.json"
    report = run_fairness_audit(output_path=output)

    assert output.exists()
    assert report["champion_model"] == "random_forest"
    assert "gender" in report["attributes"]
    assert "SeniorCitizen" in report["attributes"]
    assert report["attributes"]["gender"]["equal_opportunity_within_tolerance"] is True
