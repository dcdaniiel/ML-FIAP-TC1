import joblib
import pytest
from sklearn.linear_model import LogisticRegression

from churn.data import clean, split
from churn.predict import classify_risk, load_model, predict_churn, predict_one
from churn.train import build_pipeline


def test_load_model_raises_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "inexistente.joblib")


def test_classify_risk_buckets():
    assert classify_risk(0.10, threshold=0.35) == "baixo"
    assert classify_risk(0.45, threshold=0.35) == "médio"
    assert classify_risk(0.75, threshold=0.35) == "alto"


def test_predict_one_and_batch(raw_df, tmp_path):
    X_train, X_test, y_train, _ = split(clean(raw_df))
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X_train, y_train)
    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)
    loaded = load_model(model_path)

    sample = X_test.iloc[0].to_dict()
    single = predict_one(sample, model=loaded, threshold=0.4)
    assert 0.0 <= single["churn_probability"] <= 1.0
    assert isinstance(single["churn_prediction"], bool)
    assert single["risk_level"] in {"baixo", "médio", "alto"}
    assert single["threshold"] == 0.4

    batch = predict_churn(X_test.head(5), model=loaded, threshold=0.4)
    assert len(batch) == 5


def test_predict_churn_validates_missing_columns(raw_df):
    X_train, _, y_train, _ = split(clean(raw_df))
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X_train, y_train)
    with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
        predict_one({"tenure": 12}, model=pipe, threshold=0.5)
