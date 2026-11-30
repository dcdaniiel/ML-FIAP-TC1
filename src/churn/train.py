"""Treino e comparação de modelos com rastreio no MLflow (Etapas 1 e 2).

Fluxo de cada modelo, um run do MLflow por modelo:

1. validação cruzada estratificada no treino (nota do treino ao lado da validação);
2. ajuste no treino inteiro;
3. avaliação no teste, uma vez, e o gap de overfitting (acurácia treino - teste);
4. registro de parâmetros, métricas e do pipeline completo no MLflow.

O campeão é escolhido pela validação (ROC-AUC), nunca pelo teste, e salvo em
`models/model.joblib` com metadados em `models/metadata.json` para a API.

Uso: `uv run churn-train` e depois `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import BaseEnsemble, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import BaseDecisionTree

from churn import config
from churn.data import clean, load_raw, save_processed, split
from churn.drift import build_reference_profile, save_reference_profile
from churn.evaluate import CV_SCORING, compute_metrics, find_best_threshold
from churn.features import FEATURE_COLUMNS, build_preprocessor

SELECTION_METRIC = "cv_roc_auc"


def get_models(seed: int = config.SEED) -> dict[str, BaseEstimator]:
    """Modelos comparados nas Etapas 1 e 2: piso, linear, árvore/ensemble e MLP."""
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        "logistic_regression_balanced": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1,
        ),
        "mlp_classifier": MLPClassifier(
            hidden_layer_sizes=(64,),
            alpha=1e-2,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            max_iter=300,
            random_state=seed,
        ),
    }


def _needs_scaling(model: BaseEstimator) -> bool:
    """Árvores e ensembles de árvores dispensam padronização das numéricas."""
    return not isinstance(model, (BaseDecisionTree, BaseEnsemble))


def _skops_trusted_types(model: BaseEstimator) -> list[str] | None:
    """Tipos internos do scikit-learn exigidos pela serialização skops no MLflow."""
    if isinstance(model, (BaseDecisionTree, BaseEnsemble)):
        return ["sklearn.tree._tree.Tree"]
    if isinstance(model, MLPClassifier):
        return ["sklearn.neural_network._stochastic_optimizers.AdamOptimizer"]
    return None


def build_pipeline(model: BaseEstimator) -> Pipeline:
    """Pré-processamento + modelo: o encoder é ajustado só nos dados de treino."""
    preprocessor = build_preprocessor(scale_numeric=_needs_scaling(model))
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def setup_mlflow(
    tracking_uri: str = config.MLFLOW_TRACKING_URI,
    experiment_name: str = config.MLFLOW_EXPERIMENT_NAME,
) -> str:
    """Aponta o MLflow para o banco local e cria o experimento se ainda não existir."""
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        config.MLFLOW_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        experiment_id = mlflow.create_experiment(
            experiment_name, artifact_location=config.MLFLOW_ARTIFACTS_DIR.as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)
    return experiment_id


def _model_params(model: BaseEstimator) -> dict[str, object]:
    """Parâmetros simples do estimador, prefixados para não colidir com os do run."""
    params: dict[str, object] = {}
    for key, value in model.get_params().items():
        if value is None or isinstance(value, (str, int, float, bool)):
            params[f"model__{key}"] = value
        elif isinstance(value, tuple):
            params[f"model__{key}"] = str(value)
    return params


def train_and_log(
    name: str,
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: int = config.CV_FOLDS,
    seed: int = config.SEED,
) -> dict[str, float]:
    """Valida, treina, avalia e registra um modelo em um run do MLflow."""
    pipeline = build_pipeline(model)

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("model_name", name)
        mlflow.log_params(
            {
                "model_class": type(model).__name__,
                "scale_numeric": _needs_scaling(model),
                "seed": seed,
                "cv_folds": cv_folds,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "train_churn_rate": round(float(y_train.mean()), 4),
                **_model_params(model),
            }
        )

        # 1. Validação cruzada: é por ela que os modelos são comparados
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=CV_SCORING, return_train_score=True
        )
        results: dict[str, float] = {}
        for metric in CV_SCORING:
            results[f"cv_{metric}"] = float(scores[f"test_{metric}"].mean())
            results[f"cv_{metric}_std"] = float(scores[f"test_{metric}"].std())
            results[f"train_{metric}"] = float(scores[f"train_{metric}"].mean())

        # 2 e 3. Ajuste no treino inteiro e prova final no teste
        pipeline.fit(X_train, y_train)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        for metric, value in compute_metrics(y_test, y_proba).items():
            results[f"test_{metric}"] = float(value)

        # Overfitting: acurácia no treino inteiro menos acurácia no teste
        fit_train = compute_metrics(y_train, pipeline.predict_proba(X_train)[:, 1])
        results["fit_train_accuracy"] = float(fit_train["accuracy"])
        results["overfitting"] = results["fit_train_accuracy"] - results["test_accuracy"]

        mlflow.log_metrics(results)

        # 4. Pipeline completo (pré-processamento + modelo) como artefato
        # Inteiros declarados como float: aceitam valor ausente na inferência
        example = X_train.astype({col: "float64" for col in X_train.select_dtypes("integer")})
        signature = infer_signature(example, pipeline.predict_proba(X_train)[:, 1])
        skops_trusted = _skops_trusted_types(model)
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=example.head(3),
            skops_trusted_types=skops_trusted,
        )

    results["run_id"] = run.info.run_id
    return results


def run_training() -> pd.DataFrame:
    """Treina todos os modelos, registra no MLflow e salva o campeão."""
    config.set_seed()
    setup_mlflow()

    df = clean(load_raw())
    save_processed(df)
    X_train, X_test, y_train, y_test = split(df)

    rows = []
    for name, model in get_models().items():
        result = train_and_log(name, model, X_train, y_train, X_test, y_test)
        rows.append({"model": name, **result})
    summary = pd.DataFrame(rows).set_index("model").sort_values(SELECTION_METRIC, ascending=False)

    # Campeão escolhido pela validação cruzada, não pelo teste
    champion = str(summary.index[0])
    champion_run_id = str(summary.loc[champion, "run_id"])

    # Corte de decisão otimizado apenas nas previsões out-of-fold do treino
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    oof_proba = cross_val_predict(
        build_pipeline(get_models()[champion]),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    optimal_threshold, cv_f1_opt = find_best_threshold(y_train, oof_proba, beta=1.0)

    champion_pipeline = build_pipeline(get_models()[champion]).fit(X_train, y_train)
    test_proba = champion_pipeline.predict_proba(X_test)[:, 1]
    test_at_opt = compute_metrics(y_test, test_proba, threshold=optimal_threshold)

    client = mlflow.MlflowClient()
    client.set_tag(champion_run_id, "champion", "true")
    client.log_param(champion_run_id, "optimal_threshold", optimal_threshold)
    client.log_metric(champion_run_id, "cv_f1_optimal_threshold", cv_f1_opt)
    for metric, value in test_at_opt.items():
        client.log_metric(champion_run_id, f"test_opt_{metric}", value)

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_pipeline, config.MODEL_PATH, compress=3)

    metadata = {
        "champion_model": champion,
        "model_class": type(champion_pipeline.named_steps["model"]).__name__,
        "selection_metric": SELECTION_METRIC,
        "optimal_threshold": optimal_threshold,
        "seed": config.SEED,
        "cv_folds": config.CV_FOLDS,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_columns": FEATURE_COLUMNS,
        "cv_metrics": {
            metric: round(float(summary.loc[champion, f"cv_{metric}"]), 4) for metric in CV_SCORING
        },
        "test_metrics_default_threshold": {
            metric: round(float(summary.loc[champion, f"test_{metric}"]), 4)
            for metric in CV_SCORING
        },
        "test_metrics_optimal_threshold": {
            metric: round(float(value), 4) for metric, value in test_at_opt.items()
        },
        "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    config.MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    reference_profile = build_reference_profile(
        X_train=X_train,
        oof_proba=oof_proba,
        champion_model=champion,
        threshold=optimal_threshold,
    )
    save_reference_profile(reference_profile, config.MODEL_PATH.with_name("reference_profile.json"))

    return summary


def main() -> None:
    """Entry point `churn-train`."""
    summary = run_training()
    cv_columns = ["cv_roc_auc", "cv_pr_auc", "cv_recall", "cv_precision", "cv_f1", "cv_accuracy"]
    test_columns = [
        "test_roc_auc",
        "test_pr_auc",
        "test_f1",
        "test_recall",
        "test_precision",
        "test_accuracy",
        "overfitting",
    ]
    print("\nComparação na validação cruzada (treino), usada para escolher o campeão:")
    print(summary[cv_columns].round(3).to_string())
    print("\nProva final no teste (corte padrão 0.5):")
    print(summary[test_columns].round(3).to_string())
    print(f"\nCampeão: {summary.index[0]} -> {config.MODEL_PATH}")
    print(f"Metadados: {config.MODEL_METADATA_PATH}")
    print("Para ver os runs: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
