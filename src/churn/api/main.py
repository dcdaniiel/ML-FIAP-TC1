"""API de inferência de churn (FastAPI): montagem do app, middleware e rotas.

Organização do pacote `churn.api`:
- `schemas.py`:      contratos Pydantic de entrada/saída e exemplos do Swagger
- `dependencies.py`: modelo campeão em memória, PredictionStore e atualização de drift
- `middleware.py`:   latência, X-Request-ID, métricas e logs JSON por requisição
- `routes.py`:       endpoints HTTP
"""

from __future__ import annotations

from fastapi import FastAPI

from churn import __version__
from churn.api.dependencies import clear_model_cache
from churn.api.middleware import observability_middleware
from churn.api.routes import router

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
app.include_router(router)


def run() -> None:
    """Entry point `churn-api`: sobe o servidor local."""
    import uvicorn

    uvicorn.run("churn.api.main:app", host="0.0.0.0", port=8000, reload=True)
