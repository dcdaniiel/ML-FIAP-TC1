"""API de inferência (FastAPI). Endpoints obrigatórios: /health e /predict."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from churn import __version__, config
from churn.predict import load_metadata, load_model, predict_one

YesNo = Literal["Yes", "No"]
YesNoInternet = Literal["Yes", "No", "No internet service"]


class CustomerFeatures(BaseModel):
    """Atributos de entrada de um cliente de telecom para previsão de churn."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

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

    churn_probability: float = Field(ge=0.0, le=1.0)
    churn_prediction: bool
    risk_level: Literal["baixo", "médio", "alto"]
    threshold: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str


@lru_cache(maxsize=1)
def _cached_artifacts(model_path_str: str) -> tuple[Pipeline, dict[str, Any]]:
    """Mantém o pipeline e os metadados em memória entre requisições."""
    model = load_model(config.MODEL_PATH)
    metadata = load_metadata(config.MODEL_METADATA_PATH)
    return model, metadata


def get_artifacts() -> tuple[Pipeline, dict[str, Any]]:
    """Obtém o modelo e os metadados do caminho configurado atualmente."""
    return _cached_artifacts(str(config.MODEL_PATH))


def clear_model_cache() -> None:
    """Limpa o cache em memória (útil para testes ou troca de modelo)."""
    _cached_artifacts.cache_clear()


app = FastAPI(
    title="Churn Prediction API",
    version=__version__,
    description="Tech Challenge Fase 1 - propensão de churn de clientes de telecom.",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Verifica se a API está no ar e se o modelo campeão está disponível."""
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
            status="ok",
            version=__version__,
            model_loaded=False,
            model_name="unavailable",
        )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """Recebe os atributos de um cliente e retorna sua propensão a churn."""
    try:
        model, metadata = get_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    threshold = float(metadata.get("optimal_threshold", config.DEFAULT_THRESHOLD))
    result = predict_one(customer.model_dump(), model=model, threshold=threshold)
    return PredictionResponse(
        **result,
        model_name=str(metadata.get("champion_model", "unknown")),
        model_version=__version__,
    )


def run() -> None:
    """Entry point `churn-api`: sobe o servidor local."""
    import uvicorn

    uvicorn.run("churn.api.main:app", host="0.0.0.0", port=8000, reload=True)
