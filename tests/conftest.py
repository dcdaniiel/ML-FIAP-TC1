"""Base sintética com o mesmo formato da Telco Customer Churn (o CSV real não é versionado)."""

import numpy as np
import pandas as pd
import pytest

CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
CATEGORICAL_COLUMNS = list(CATEGORIES)


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """200 clientes fictícios; os 3 primeiros têm tenure 0 e TotalCharges em branco."""
    rng = np.random.default_rng(0)
    n = 200
    tenure = rng.integers(1, 73, n)
    tenure[:3] = 0
    monthly = rng.uniform(18, 119, n).round(2)
    total = (tenure * monthly).round(2).astype(str)
    total[:3] = " "
    df = pd.DataFrame(
        {
            "customerID": [f"{i:04d}-TEST" for i in range(n)],
            "SeniorCitizen": rng.integers(0, 2, n),
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }
    )
    for column in CATEGORICAL_COLUMNS:
        df[column] = rng.choice(CATEGORIES[column], n)
    churn_prob = np.where(df["Contract"] == "Month-to-month", 0.45, 0.1)
    df["Churn"] = np.where(rng.random(n) < churn_prob, "Yes", "No")
    return df
