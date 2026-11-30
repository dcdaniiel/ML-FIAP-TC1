<p align="center">
  <img src="docs/assets/banner.svg" alt="ML-FIAP-TC1 - Pipeline Preditivo de Churn" width="100%">
</p>

# ML-FIAP-TC1 - Pipeline Preditivo de Churn

Tech Challenge da Fase 1 da Pós Tech em Machine Learning Engineering (FIAP).

Uma operadora de telecomunicações está perdendo clientes em ritmo acelerado. Este repositório implementa o pipeline completo — da análise exploratória (EDA) e formulação de negócio ao modelo campeão servido via API REST (FastAPI) e empacotado com Docker — utilizando o ecossistema **Scikit-Learn** (Regressão Logística, Random Forest e MLPClassifier) com rastreamento de experimentos no **MLflow**.

## Estrutura

```text
.
├── data/
│   ├── raw/            # dataset Telco Customer Churn (versionado para reprodutibilidade)
│   └── processed/      # base limpa gerada pelo pipeline de treino
├── docs/               # ML Canvas, Model Card e materiais técnicos de apoio
├── models/             # modelo campeão (.joblib) e metadados (.json)
├── monitoring/         # Prometheus e dashboard Grafana (p50/p80/p95/p99 e drift)
├── notebooks/          # experimentação executada (EDA e comparação no MLflow)
├── src/churn/          # código produtivo modular
│   ├── config.py       # caminhos, seed global e constantes
│   ├── data.py         # carga, limpeza determinística e split estratificado
│   ├── features.py     # pré-processamento (ColumnTransformer)
│   ├── evaluate.py     # métricas e otimização de threshold na validação
│   ├── train.py        # treino, validação cruzada, MLflow e export do campeão
│   ├── predict.py      # carga do modelo campeão e inferência
│   ├── observability.py # logs JSON, percentis de latência e métricas Prometheus
│   └── api/main.py     # API FastAPI (/health, /predict, /metrics, /metrics/summary)
├── tests/              # suíte automatizada com pytest
├── Dockerfile          # imagem produtiva isolada da API de inferência
└── docker-compose.yml  # stack local: API + MLflow + Prometheus + Grafana
```

Notebooks ficam restritos à experimentação; toda lógica produtiva vive em `src/churn/`.

## Resultados dos Modelos

Comparação com validação cruzada estratificada (`StratifiedKFold`, 5 folds no treino, `seed = 42`):

| Modelo | ROC-AUC (CV) | PR-AUC (CV) | ROC-AUC (Teste) | PR-AUC (Teste) | F1 (Teste) | Recall (Teste) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (campeão, corte 0,35)** | **0,848** | **0,663** | **0,842** | **0,655** | **0,621** | **0,711** |
| Random Forest (corte padrão 0,50) | 0,848 | 0,663 | 0,842 | 0,655 | 0,586 | 0,519 |
| Regressão Logística (baseline) | 0,846 | 0,662 | 0,842 | 0,634 | 0,606 | 0,561 |
| Regressão Logística Balanceada | 0,846 | 0,660 | 0,842 | 0,633 | 0,614 | 0,783 |
| MLPClassifier | 0,845 | 0,653 | 0,842 | 0,635 | 0,564 | 0,489 |
| Dummy (piso — classe majoritária) | 0,500 | 0,265 | 0,500 | 0,265 | 0,000 | 0,000 |

O campeão (`random_forest`) é escolhido pela validação cruzada (`cv_roc_auc`), tem seu corte de decisão (`0.35`) calibrado apenas nas probabilidades *out-of-fold* do treino e já está salvo em `models/model.joblib` com metadados em `models/metadata.json`. Detalhes completos em [docs/model_card.md](docs/model_card.md).

## Setup Local

Requisitos: Python 3.12 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

Para executar os notebooks também:

```bash
uv sync --extra dev --extra notebooks
```

Variáveis de ambiente opcionais estão documentadas em `.env.example`.

## Execução

### 1. Treinar e comparar os modelos (MLflow)

```bash
uv run churn-train
```

O comando limpa a base (`data/processed/telco_churn_clean.csv`), treina os 5 modelos (Dummy, Regressão Logística, Regressão Logística Balanceada, Random Forest e MLPClassifier) com validação cruzada estratificada, registra cada experimento no MLflow e exporta o campeão para `models/model.joblib` + `models/metadata.json`.

Para inspecionar os experimentos no MLflow:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Interface disponível em `http://localhost:5000` (experimento `churn-telco`).

### 2. Subir a API de inferência localmente

Como o modelo campeão já está versionado em `models/model.joblib`, a API pode ser executada imediatamente após o clone e `uv sync`:

```bash
uv run churn-api
```

Documentação interativa (Swagger UI): `http://localhost:8000/docs`.

#### Exemplo de uso dos endpoints

Verificar saúde da API:

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "version": "0.1.0",
  "model_loaded": true,
  "model_name": "random_forest"
}
```

Solicitar previsão de propensão a churn:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "TotalCharges": 256.5
  }'
```

Resposta:

```json
{
  "churn_probability": 0.6953,
  "churn_prediction": true,
  "risk_level": "alto",
  "threshold": 0.35,
  "model_name": "random_forest",
  "model_version": "0.1.0"
}
```

### 3. Observabilidade, Docker, Prometheus e Grafana

A API emite **logs estruturados em JSON** no `stdout` (com `X-Request-ID`, `X-Process-Time-Ms`, latência de inferência e sem PII) e expõe dois endpoints de monitoramento:

- `GET /metrics/summary` — resumo JSON com **latência `p50`, `p80`, `p95`, `p99`**, taxa de erro e distribuição por faixa de risco.
- `GET /metrics` — métricas no formato **Prometheus** (`churn_http_request_duration_seconds`, `churn_http_requests_total`, `churn_predictions_total`, `churn_prediction_probability`, `churn_model_loaded`).

Para subir a stack completa isolada (**API + MLflow + Prometheus + Grafana**, com os 5 experimentos populados automaticamente no MLflow na primeira subida e dashboard pré-provisionado no Grafana):

```bash
docker compose up --build
```

Serviços disponíveis após subir:
- **Swagger UI:** `http://localhost:8000/docs` (com exemplos prontos de alto e baixo risco)
- **Resumo de latência (p50–p99):** `http://localhost:8000/metrics/summary`
- **MLflow UI:** `http://localhost:5001` (experimento `churn-telco` populado automaticamente com os 5 modelos e volume persistente `mlflow_data`)
- **Prometheus:** `http://localhost:9090`
- **Grafana:** `http://localhost:3000` (usuário/senha padrão `admin`/`admin`, pasta **ML Monitoring** → *Churn API — Latência (p50/p80/p95/p99), Erros e Drift*)

Para rodar apenas o container isolado da API:

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

### 4. Testes e Lint

```bash
uv run pytest
uv run ruff check .
```

## Etapas do Projeto

| Etapa | Foco | Entregável |
| --- | --- | --- |
| 1 | Entendimento e preparação: ML Canvas, EDA, métricas, baseline logístico | `docs/ml_canvas.md`, `notebooks/eda.ipynb`, baseline |
| 2 | Modelagem: Random Forest, MLPClassifier, validação cruzada, MLflow | `notebooks/baseline_mlflow.ipynb`, `models/model.joblib` |
| 3 | Engenharia: refatoração em `src/churn/`, `pytest`, FastAPI + Docker | Pacote modular, API `/health` e `/predict`, `Dockerfile` |
| 4 | Documentação: Model Card, README final, vídeo STAR | `docs/model_card.md`, `README.md` |

## Reprodutibilidade

- Seed global fixada em `churn.config.SEED` (`42`), aplicada via `set_seed()`.
- Dependências travadas em `uv.lock` (Python `3.12`).
- Dataset bruto, base tratada e modelo campeão versionados para execução imediata em qualquer máquina ou container.

## Convenção de Commits

Commits atômicos seguindo [Conventional Commits](https://www.conventionalcommits.org/pt-br/). Regras, exemplos e ativação dos hooks locais em [CONTRIBUTING.md](CONTRIBUTING.md):

```bash
git config core.hooksPath .githooks
git config commit.template .gitmessage
```

## Documentação (ordem sequencial das etapas)

Trilha completa em [docs/README.md](docs/README.md):

1. [ML Canvas](docs/ml_canvas.md) — formulação do problema e métricas de negócio *(Etapa 1)*
2. [EDA e preparação de dados](docs/eda_e_preparacao_de_dados.md) — variações de limpeza, outliers, escala, split e prevenção de leakage *(Etapa 1)*
3. [Formas de encoding](docs/formas_de_encoding.md) — variações de codificação categórica e guia de escolha *(Etapa 1)*
4. [Seleção de features](docs/selecao_de_features.md) — Filter, Wrapper, Embedded, *Permutation Importance* e ranking real do campeão *(Etapas 1 e 2)*
5. [Métricas de avaliação](docs/metricas_de_avaliacao.md) — métricas técnicas, corte de decisão e cenários de negócio *(Etapas 1 e 2)*
6. [Modelos e validação](docs/modelos_e_validacao.md) — famílias lineares, árvores/ensembles, MLP, CV e MLflow *(Etapa 2)*
7. [Engenharia, API e Docker](docs/engenharia_api_e_docker.md) — refatoração `src/`, serialização, testes, FastAPI, observabilidade (p50–p99, Grafana) e Docker *(Etapa 3)*
8. [Model Card](docs/model_card.md) — resultados finais do campeão, limitações e vieses *(Etapa 4)*
