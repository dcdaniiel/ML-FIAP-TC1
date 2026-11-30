"""Bootstrap automático do MLflow: popula os experimentos na primeira subida e inicia a UI."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

import mlflow

from churn import config
from churn.observability import configure_logging, log_event
from churn.train import run_training, setup_mlflow

logger = configure_logging()


def _ensure_storage_dirs(tracking_uri: str, artifacts_dir: Path) -> None:
    """Garante a existência dos diretórios do banco SQLite e dos artefatos."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    prefix = "sqlite:///"
    if tracking_uri.startswith(prefix):
        db_path = Path(tracking_uri.removeprefix(prefix))
        db_path.parent.mkdir(parents=True, exist_ok=True)


def ensure_mlflow_populated(
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    artifacts_dir: Path | None = None,
    train_fn: Callable[[], object] = run_training,
) -> bool:
    """Executa o treino inicial caso o experimento ainda não tenha runs registrados.

    Retorna True se executou o bootstrap e False se os experimentos já existiam.
    """
    uri = tracking_uri or config.MLFLOW_TRACKING_URI
    exp_name = experiment_name or config.MLFLOW_EXPERIMENT_NAME
    art_dir = artifacts_dir or config.MLFLOW_ARTIFACTS_DIR

    _ensure_storage_dirs(uri, art_dir)
    experiment_id = setup_mlflow(tracking_uri=uri, experiment_name=exp_name)
    existing = mlflow.search_runs([experiment_id], max_results=1)

    if len(existing) > 0:
        log_event(
            logger,
            logging.INFO,
            "mlflow_bootstrap_skipped",
            experiment=exp_name,
            tracking_uri=uri,
        )
        return False

    log_event(
        logger,
        logging.INFO,
        "mlflow_bootstrap_started",
        experiment=exp_name,
        tracking_uri=uri,
    )
    train_fn()
    log_event(
        logger,
        logging.INFO,
        "mlflow_bootstrap_completed",
        experiment=exp_name,
        tracking_uri=uri,
    )
    return True


def main() -> None:
    """Entry point `churn-mlflow`: garante experimentos populados e sobe o MLflow server."""
    ensure_mlflow_populated()
    host = os.getenv("MLFLOW_HOST", "0.0.0.0")
    port = os.getenv("MLFLOW_SERVER_PORT", "5000")
    allowed_hosts = os.getenv("MLFLOW_ALLOWED_HOSTS", "localhost:*,127.0.0.1:*,mlflow:*")

    cmd = [
        "mlflow",
        "server",
        "--backend-store-uri",
        config.MLFLOW_TRACKING_URI,
        "--default-artifact-root",
        str(config.MLFLOW_ARTIFACTS_DIR),
        "--host",
        host,
        "--port",
        port,
        "--allowed-hosts",
        allowed_hosts,
    ]
    log_event(logger, logging.INFO, "mlflow_server_starting", host=host, port=port)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
