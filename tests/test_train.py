import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from churn import config
from churn.data import clean, split
from churn.mlflow_boot import ensure_mlflow_populated
from churn.train import build_pipeline, get_models, setup_mlflow, train_and_log


def test_get_models_includes_linear_tree_and_mlp():
    models = get_models()
    classes = {type(model) for model in models.values()}
    assert LogisticRegression in classes
    assert RandomForestClassifier in classes
    assert MLPClassifier in classes


def test_build_pipeline_scales_linear_and_mlp_only():
    rf_pipe = build_pipeline(RandomForestClassifier(n_estimators=10, random_state=42))
    lr_pipe = build_pipeline(LogisticRegression())
    mlp_pipe = build_pipeline(MLPClassifier(max_iter=10))

    rf_num = {n: t for n, t, _ in rf_pipe.named_steps["preprocessor"].transformers}["numeric"]
    lr_num = {n: t for n, t, _ in lr_pipe.named_steps["preprocessor"].transformers}["numeric"]
    mlp_num = {n: t for n, t, _ in mlp_pipe.named_steps["preprocessor"].transformers}["numeric"]

    assert rf_num == "passthrough"
    assert isinstance(lr_num, StandardScaler)
    assert isinstance(mlp_num, StandardScaler)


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


def test_ensure_mlflow_populated_bootstraps_once(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'boot' / 'mlflow.db'}"
    artifacts = tmp_path / "boot" / "mlruns"
    monkeypatch.setattr(config, "MLFLOW_ARTIFACTS_DIR", artifacts)
    calls = 0

    def fake_train() -> None:
        nonlocal calls
        calls += 1
        with mlflow.start_run(run_name="dummy_run"):
            mlflow.log_metric("cv_roc_auc", 0.85)

    first = ensure_mlflow_populated(
        tracking_uri=uri,
        experiment_name="test-boot",
        artifacts_dir=artifacts,
        train_fn=fake_train,
    )
    second = ensure_mlflow_populated(
        tracking_uri=uri,
        experiment_name="test-boot",
        artifacts_dir=artifacts,
        train_fn=fake_train,
    )

    assert first is True
    assert second is False
    assert calls == 1
