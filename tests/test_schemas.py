import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from churn.api.main import app
from churn.api.schemas import (
    HIGH_RISK_EXAMPLE,
    LOW_RISK_EXAMPLE,
    CustomerFeatures,
    PredictionResponse,
)
from churn.features import FEATURE_COLUMNS

client = TestClient(app)


def test_examples_are_valid_customer_features():
    for example in (HIGH_RISK_EXAMPLE, LOW_RISK_EXAMPLE):
        assert CustomerFeatures(**example).model_dump() == example


def test_schema_fields_match_model_feature_columns():
    """O contrato da API precisa expor exatamente as features que o modelo espera."""
    assert sorted(CustomerFeatures.model_fields) == sorted(FEATURE_COLUMNS)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenure", -1),
        ("MonthlyCharges", -10.0),
        ("TotalCharges", -0.01),
        ("SeniorCitizen", 2),
        ("Contract", "Weekly"),
        ("gender", "Other"),
    ],
)
def test_customer_features_rejects_out_of_range_values(field, value):
    with pytest.raises(ValidationError):
        CustomerFeatures(**{**HIGH_RISK_EXAMPLE, field: value})


def test_customer_features_requires_every_field():
    incomplete = {k: v for k, v in HIGH_RISK_EXAMPLE.items() if k != "Contract"}
    with pytest.raises(ValidationError):
        CustomerFeatures(**incomplete)


def test_prediction_response_probability_must_be_between_0_and_1():
    base = {
        "prediction_id": "pred-abc",
        "churn_prediction": True,
        "risk_level": "alto",
        "threshold": 0.35,
        "model_name": "random_forest",
        "model_version": "0.1.0",
    }
    assert PredictionResponse(churn_probability=0.7, **base).churn_probability == 0.7
    with pytest.raises(ValidationError):
        PredictionResponse(churn_probability=1.2, **base)


def test_predict_returns_422_when_required_field_is_missing():
    incomplete = {k: v for k, v in HIGH_RISK_EXAMPLE.items() if k != "tenure"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422
    assert any("tenure" in str(err["loc"]) for err in response.json()["detail"])
