"""Carga, limpeza e split do dataset (Etapa 1).

Mesmo preparo do `notebooks/eda.ipynb`, em funções puras e testáveis.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import (
    ID_COLUMN,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    SEED,
    TARGET,
    TEST_SIZE,
)


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Lê o CSV bruto da Telco Customer Churn."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige tipos, trata ausentes e converte o alvo para 0/1.

    - `TotalCharges` chega como texto; os 11 vazios são clientes com `tenure` 0,
      que ainda não tiveram fatura, então viram 0. É uma regra fixa, sem estatística
      da base, por isso pode rodar antes do split sem vazamento.
    - `customerID` só identifica o cliente e sai da base.
    - `Churn` vira 1 (cancela) e 0 (fica).
    """
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce").fillna(0.0)
    cleaned = cleaned.drop(columns=[ID_COLUMN], errors="ignore")
    if TARGET in cleaned.columns:
        cleaned[TARGET] = cleaned[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return cleaned


def split(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separa treino e teste, mantendo a mesma taxa de churn nos dois lados."""
    features = df.drop(columns=[TARGET])
    target = df[TARGET]
    return train_test_split(
        features, target, test_size=test_size, random_state=seed, stratify=target
    )


def save_processed(df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH) -> Path:
    """Persiste a base limpa (antes do encoding) em `data/processed/`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
