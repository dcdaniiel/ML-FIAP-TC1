"""API de inferência (FastAPI) com Swagger enriquecido, logs JSON e métricas Prometheus."""

from __future__ import annotations

import logging
import time
import uuid
from functools import lru_cache
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from churn import __version__, config
from churn.drift import PredictionStore, load_reference_profile
from churn.observability import (
    HTTP_REQUESTS_IN_PROGRESS,
    MODEL_ERRORS_TOTAL,
    MODEL_LOADED_GAUGE,
    configure_logging,
    log_event,
    observe_drift_and_quality,
    observe_http_request,
    observe_model_loaded,
    observe_prediction,
    prometheus_payload,
    tracker,
)
from churn.predict import load_metadata, load_model, predict_one

logger = configure_logging()

YesNo = Literal["Yes", "No"]
YesNoInternet = Literal["Yes", "No", "No internet service"]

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

HIGH_RISK_EXAMPLE = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 256.5,
}

LOW_RISK_EXAMPLE = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 65,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 64.0,
    "TotalCharges": 4160.0,
}


class CustomerFeatures(BaseModel):
    """Atributos de entrada de um cliente de telecom para previsão de churn."""

    model_config = ConfigDict(json_schema_extra={"example": HIGH_RISK_EXAMPLE})

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1] = Field(description="1 se cliente idoso, 0 caso contrário")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, description="Meses de permanência na operadora")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoInternet
    OnlineBackup: YesNoInternet
    DeviceProtection: YesNoInternet
    TechSupport: YesNoInternet
    StreamingTV: YesNoInternet
    StreamingMovies: YesNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0.0, description="Valor da mensalidade atual")
    TotalCharges: float = Field(ge=0.0, description="Valor total acumulado faturado")


class HealthResponse(BaseModel):
    """Resposta do endpoint de verificação de saúde da API."""

    status: str
    version: str
    model_loaded: bool
    model_name: str


class PredictionResponse(BaseModel):
    """Resposta do endpoint de previsão de propensão a churn."""

    prediction_id: str
    churn_probability: float = Field(ge=0.0, le=1.0)
    churn_prediction: bool
    risk_level: Literal["baixo", "médio", "alto"]
    threshold: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str


class FeedbackRequest(BaseModel):
    """Rótulo real (delayed ground truth) para fechar o loop de qualidade em produção."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prediction_id": "pred-0123456789ab",
                "actual_churn": True,
                "is_control": False,
            }
        }
    )

    prediction_id: str = Field(min_length=4, description="ID retornado por POST /predict")
    actual_churn: bool = Field(description="True se o cliente realmente cancelou, False se ficou")
    is_control: bool = Field(
        default=False,
        description="True se o cliente pertence ao grupo controle (sem campanha de retenção)",
    )


class FeedbackResponse(BaseModel):
    """Confirmação de registro de feedback real."""

    status: str
    prediction_id: str
    actual_churn: bool
    is_control: bool


class LatencyPercentiles(BaseModel):
    """Percentis de latência em milissegundos."""

    avg_ms: float
    p50_ms: float
    p80_ms: float
    p95_ms: float
    p99_ms: float


class PredictionStats(BaseModel):
    """Estatísticas agregadas das inferências realizadas."""

    total: int
    predicted_churn_rate: float
    by_risk_level: dict[str, int]


class MetricsSummaryResponse(BaseModel):
    """Resumo operacional de latência (p50, p80, p95, p99), erros e predições."""

    total_requests: int
    error_requests: int
    error_rate: float
    status_counts: dict[str, int]
    latency_all_routes: LatencyPercentiles
    latency_predict: LatencyPercentiles
    predictions: PredictionStats


@lru_cache(maxsize=1)
def _cached_artifacts(model_path_str: str) -> tuple[Pipeline, dict[str, Any]]:
    """Mantém o pipeline e os metadados em memória entre requisições."""
    start = time.perf_counter()
    try:
        model = load_model(config.MODEL_PATH)
        metadata = load_metadata(config.MODEL_PATH.with_name("metadata.json"))
    except FileNotFoundError as exc:
        MODEL_LOADED_GAUGE.set(0)
        MODEL_ERRORS_TOTAL.labels(error_type="model_not_found").inc()
        log_event(
            logger,
            logging.ERROR,
            "model_load_failed",
            model_path=model_path_str,
            error=str(exc),
        )
        raise

    load_seconds = time.perf_counter() - start
    load_ms = round(load_seconds * 1000, 3)
    observe_model_loaded(metadata=metadata, model_version=__version__, load_seconds=load_seconds)
    log_event(
        logger,
        logging.INFO,
        "model_loaded",
        model_path=model_path_str,
        model_name=str(metadata.get("champion_model", "unknown")),
        threshold=float(metadata.get("optimal_threshold", config.DEFAULT_THRESHOLD)),
        load_ms=load_ms,
    )
    return model, metadata


@lru_cache(maxsize=2)
def _cached_store(db_path_str: str) -> PredictionStore:
    """Mantém instância do PredictionStore por caminho de banco configurado."""
    return PredictionStore(config.PREDICTION_STORE_PATH)


def get_prediction_store() -> PredictionStore:
    """Retorna o PredictionStore configurado atualmente."""
    return _cached_store(str(config.PREDICTION_STORE_PATH))


def get_reference_profile() -> dict[str, Any] | None:
    """Carrega o perfil estatístico de referência junto ao modelo campeão."""
    return load_reference_profile(config.MODEL_PATH.with_name("reference_profile.json"))


def _refresh_drift_gauges(window_size: int = 1000) -> dict[str, Any]:
    """Recalcula PSI e qualidade online e publica nos Gauges Prometheus."""
    snapshot = get_prediction_store().compute_snapshot(
        reference_profile=get_reference_profile(),
        window_size=window_size,
    )
    observe_drift_and_quality(snapshot)
    return snapshot


def get_artifacts() -> tuple[Pipeline, dict[str, Any]]:
    """Obtém o modelo e os metadados do caminho configurado atualmente."""
    return _cached_artifacts(str(config.MODEL_PATH))


def clear_model_cache() -> None:
    """Limpa os caches em memória (útil para testes ou troca de modelo)."""
    _cached_artifacts.cache_clear()
    _cached_store.cache_clear()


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


@app.middleware("http")
async def observability_middleware(request: Request, call_next) -> Response:
    """Mede latência, saturação, tamanho de payload, X-Request-ID e emite log JSON."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    path = request.url.path
    method = request.method
    req_size = int(request.headers.get("content-length") or 0)
    start = time.perf_counter()

    if path != "/metrics":
        HTTP_REQUESTS_IN_PROGRESS.labels(method=method, path=path).inc()
    try:
        response = await call_next(request)
    finally:
        if path != "/metrics":
            HTTP_REQUESTS_IN_PROGRESS.labels(method=method, path=path).dec()

    duration_seconds = time.perf_counter() - start
    duration_ms = round(duration_seconds * 1000, 3)
    resp_size = int(response.headers.get("content-length") or 0)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.3f}"

    if path != "/metrics":
        observe_http_request(
            method=method,
            path=path,
            status_code=response.status_code,
            duration_seconds=duration_seconds,
            request_size_bytes=req_size,
            response_size_bytes=resp_size,
        )
        log_event(
            logger,
            logging.INFO if response.status_code < 400 else logging.WARNING,
            "http_request",
            request_id=request_id,
            method=method,
            path=path,
            status_code=response.status_code,
            duration_ms=duration_ms,
            request_bytes=req_size,
            response_bytes=resp_size,
        )

    return response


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

    _refresh_drift_gauges()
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
    return _refresh_drift_gauges(window_size=window_size)


@app.get(
    "/metrics",
    tags=["Observabilidade"],
    summary="Exposição de métricas no formato Prometheus",
    include_in_schema=True,
)
def metrics_prometheus() -> Response:
    """Endpoint coletado pelo Prometheus para alimentar os dashboards no Grafana."""
    _refresh_drift_gauges()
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
