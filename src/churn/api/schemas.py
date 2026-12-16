"""Contratos de entrada e saída da API (schemas Pydantic) e exemplos do Swagger."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
YesNoInternet = Literal["Yes", "No", "No internet service"]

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
