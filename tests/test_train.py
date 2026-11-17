import mlflow
from sklearn.linear_model import LogisticRegression

from churn import config
from churn.data import clean, split
from churn.train import setup_mlflow, train_and_log


def test_train_and_log_records_run(raw_df, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MLFLOW_ARTIFACTS_DIR", tmp_path / "mlruns")
    setup_mlflow(f"sqlite:///{tmp_path / 'mlflow.db'}", "test-churn")

    X_train, X_test, y_train, y_test = split(clean(raw_df))
    result = train_and_log(
        "logistic_regression",
        LogisticRegression(max_iter=500),
        X_train,
        y_train,
        X_test,
        y_test,
        cv_folds=3,
    )

    run = mlflow.get_run(result["run_id"])
    for key in ["cv_roc_auc", "train_roc_auc", "test_recall", "test_f1", "overfitting"]:
        assert key in run.data.metrics
    assert run.data.params["model_class"] == "LogisticRegression"

    model = mlflow.sklearn.load_model(f"runs:/{result['run_id']}/model")
    assert model.predict_proba(X_test).shape == (len(X_test), 2)
