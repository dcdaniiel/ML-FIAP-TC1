"""Pré-processamento (Etapas 1 e 3).

O `ColumnTransformer` entra dentro do `Pipeline` do modelo. Assim ele é ajustado
só no treino de cada fold da validação cruzada, e o modelo salvo já recebe os
dados brutos (depois de `clean`).
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Monta o pré-processamento.

    - Numéricas: padronizadas (média 0, desvio 1) quando `scale_numeric`, o que ajuda
      a regressão logística e a MLP a convergirem. Árvores não precisam disso.
    - Categóricas: one-hot, com uma coluna só para as binárias (`drop="if_binary"`)
      e categorias novas ignoradas na inferência.
    """
    numeric = StandardScaler() if scale_numeric else "passthrough"
    categorical = OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_COLUMNS),
            ("categorical", categorical, CATEGORICAL_COLUMNS),
        ]
    )
