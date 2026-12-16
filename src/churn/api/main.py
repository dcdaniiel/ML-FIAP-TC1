"""API de inferência (FastAPI) com Swagger enriquecido, logs JSON e métricas Prometheus."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException, Query, Request, Response

from churn import __version__, config
from churn.api.dependencies import (
    clear_model_cache,
    get_artifacts,
    get_prediction_store,
    refresh_drift_gauges,
)
from churn.api.middleware import observability_middleware
from churn.api.schemas import (
    HIGH_RISK_EXAMPLE,
    LOW_RISK_EXAMPLE,
    CustomerFeatures,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MetricsSummaryResponse,
    PredictionResponse,
)
from churn.observability import (
    configure_logging,
    log_event,
    observe_prediction,
    prometheus_payload,
    tracker,
)
from churn.predict import predict_one

logger = configure_logging()

__all__ = ["app", "clear_model_cache", "run"]

OPENAPI_TAGS = [
    {
        "name": "Operação",
        "description": "Verificação de saúde e disponibilidade do modelo em memória.",
    },
    {
        "name": "Inferência",
        "description": "Classificação de propensão a churn com probabilidade e faixa de risco.",
    },
    {
        "name": "Observabilidade",
        "description": "Métricas Prometheus (Grafana) e resumo de latência (p50, p80, p95, p99).",
    },
]


app = FastAPI(
    title="Churn Prediction API",
    version=__version__,
    description=(
        "Tech Challenge Fase 1 — API de inferência de propensão a churn em telecomunicações "
        "com logs estruturados em JSON, rastreamento de latência (p50, p80, p95, p99) "
        "e exportação de métricas para Prometheus/Grafana."
    ),
    openapi_tags=OPENAPI_TAGS,
    docs_url="/docs",
    redoc_url="/redoc",
)


app.middleware("http")(observability_middleware)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Operação"],
    summary="Verifica disponibilidade da API e do modelo",
)
def health() -> HealthResponse:
    """Verifica se a API está no ar e se o modelo campeão está carregado."""
    try:
        _, metadata = get_artifacts()
        return HealthResponse(
            status="ok",
            version=__version__,
            model_loaded=True,
            model_name=str(metadata.get("champion_model", "unknown")),
        )
    except FileNotFoundError:
        return HealthResponse(
            status="degraded",
            version=__version__,
            model_loaded=False,
            model_name="unavailable",
        )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Inferência"],
    summary="Prevê a propensão de churn de um cliente",
    responses={
        503: {"description": "Modelo campeão indisponível no disco"},
    },
)
def predict(
    request: Request,
    customer: Annotated[
        CustomerFeatures,
        Body(
            openapi_examples={
                "alto_risco": {
                    "summary": "Cliente de alto risco (contrato mensal + fibra)",
                    "description": "Perfil típico com alta propensão a cancelamento.",
                    "value": HIGH_RISK_EXAMPLE,
                },
                "baixo_risco": {
                    "summary": "Cliente de baixo risco (contrato 2 anos + débito automático)",
                    "description": "Perfil estável com longa permanência e adicionais ativos.",
                    "value": LOW_RISK_EXAMPLE,
                },
            }
        ),
    ],
) -> PredictionResponse:
    """Recebe os atributos de um cliente e retorna sua propensão a churn."""
    start = time.perf_counter()
    try:
        model, metadata = get_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    threshold = float(metadata.get("optimal_threshold", config.DEFAULT_THRESHOLD))
    model_name = str(metadata.get("champion_model", "unknown"))
    payload = customer.model_dump()
    result = predict_one(payload, model=model, threshold=threshold)
    inference_seconds = time.perf_counter() - start
    inference_ms = round(inference_seconds * 1000, 3)
    prediction_id = f"pred-{uuid.uuid4().hex[:12]}"

    get_prediction_store().record_prediction(
        prediction_id=prediction_id,
        model_name=model_name,
        threshold=result["threshold"],
        churn_probability=result["churn_probability"],
        churn_prediction=result["churn_prediction"],
        risk_level=result["risk_level"],
        features=payload,
    )
    observe_prediction(
        probability=result["churn_probability"],
        prediction=result["churn_prediction"],
        risk_level=result["risk_level"],
        model_name=model_name,
        inference_seconds=inference_seconds,
        features=payload,
    )
    log_event(
        logger,
        logging.INFO,
        "prediction_served",
        request_id=getattr(request.state, "request_id", None),
        prediction_id=prediction_id,
        model_name=model_name,
        churn_probability=result["churn_probability"],
        churn_prediction=result["churn_prediction"],
        risk_level=result["risk_level"],
        threshold=result["threshold"],
        inference_ms=inference_ms,
    )

    return PredictionResponse(
        prediction_id=prediction_id,
        **result,
        model_name=model_name,
        model_version=__version__,
    )


@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    tags=["Observabilidade"],
    summary="Registra rótulo real (ground truth) para acompanhar qualidade online",
    responses={404: {"description": "prediction_id não encontrado no PredictionStore"}},
)
def record_feedback(request: Request, feedback: FeedbackRequest) -> FeedbackResponse:
    """Associa o desfecho real (`actual_churn`) a uma predição prévia para métricas no tempo."""
    updated = get_prediction_store().record_feedback(
        prediction_id=feedback.prediction_id,
        actual_churn=feedback.actual_churn,
        is_control=feedback.is_control,
    )
    if not updated:
        raise HTTPException(
            status_code=404,
            detail=f"Predição '{feedback.prediction_id}' não encontrada.",
        )

    refresh_drift_gauges()
    log_event(
        logger,
        logging.INFO,
        "feedback_recorded",
        request_id=getattr(request.state, "request_id", None),
        prediction_id=feedback.prediction_id,
        actual_churn=feedback.actual_churn,
        is_control=feedback.is_control,
    )
    return FeedbackResponse(
        status="recorded",
        prediction_id=feedback.prediction_id,
        actual_churn=feedback.actual_churn,
        is_control=feedback.is_control,
    )


@app.get(
    "/monitoring/drift",
    tags=["Observabilidade"],
    summary="Calcula PSI (Score + Data Drift) e qualidade real online (ROC-AUC, Recall, F1)",
)
def monitoring_drift(
    window_size: int = Query(default=1000, ge=10, le=50000),
) -> dict[str, Any]:
    """Retorna PSI por score/feature contra o treino e métricas reais sobre rótulos recebidos."""
    return refresh_drift_gauges(window_size=window_size)


@app.get(
    "/metrics",
    tags=["Observabilidade"],
    summary="Exposição de métricas no formato Prometheus",
    include_in_schema=True,
)
def metrics_prometheus() -> Response:
    """Endpoint coletado pelo Prometheus para alimentar os dashboards no Grafana."""
    refresh_drift_gauges()
    payload, content_type = prometheus_payload()
    return Response(content=payload, media_type=content_type)


@app.get(
    "/metrics/summary",
    response_model=MetricsSummaryResponse,
    tags=["Observabilidade"],
    summary="Resumo JSON de latência (p50, p80, p95, p99), erros e predições",
)
def metrics_summary() -> MetricsSummaryResponse:
    """Retorna percentis de latência (p50, p80, p95, p99), taxa de erro e distribuição de risco."""
    return MetricsSummaryResponse(**tracker.snapshot())


def run() -> None:
    """Entry point `churn-api`: sobe o servidor local."""
    import uvicorn

    uvicorn.run("churn.api.main:app", host="0.0.0.0", port=8000, reload=True)
