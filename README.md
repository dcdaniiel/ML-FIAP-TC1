<p align="center">
  <img src="docs/assets/banner.svg" alt="ML-FIAP-TC1 - Pipeline Preditivo de Churn" width="100%">
</p>

# ML-FIAP-TC1 - Pipeline Preditivo de Churn

Tech Challenge da Fase 1 da Pós Tech em Machine Learning Engineering (FIAP).

Uma operadora de telecomunicações está perdendo clientes em ritmo acelerado. Este repositório implementa o pipeline completo — da análise exploratória (EDA) e formulação de negócio ao modelo campeão servido via API REST (**FastAPI**), rastreado no **MLflow**, monitorado com **Prometheus + Grafana** e empacotado com **Docker** — utilizando o ecossistema **Scikit-Learn** (Regressão Logística, Random Forest e MLPClassifier).

---

## Início Rápido com Docker (recomendado)

O dataset, a base limpa e o modelo campeão já estão versionados no repositório. Com o Docker instalado, um único comando sobe toda a plataforma:

```bash
git clone https://github.com/dcdaniiel/ML-FIAP-TC1.git
cd ML-FIAP-TC1
docker compose up --build
```

Na primeira subida, o container `mlflow` executa automaticamente o treinamento inicial (~15–20s) e popula os 5 modelos no experimento `churn-telco` (persistido no volume `mlflow_data`). A API sobe imediatamente usando o modelo campeão versionado.

### Serviços disponíveis

| Serviço | Endereço | O que fazer ao abrir |
| --- | --- | --- |
| **Swagger UI (API)** | `http://localhost:8000/docs` | Testar `/health` e `/predict` com os exemplos prontos (`alto_risco` e `baixo_risco`) |
| **ReDoc (OpenAPI)** | `http://localhost:8000/redoc` | Visualizar o contrato completo da API |
| **Latência p50–p99 (JSON)** | `http://localhost:8000/metrics/summary` | Consultar percentis `p50`, `p80`, `p95`, `p99`, taxa de erro e distribuição de risco |
| **MLflow UI** | `http://localhost:5001` | Abrir o experimento `churn-telco`, comparar os 5 modelos e ver o campeão (`champion = true`) |
| **Prometheus** | `http://localhost:9090` | Consultar métricas brutas e as 5 regras de alerta em `/alerts` |
| **Grafana** | `http://localhost:3000` | Login `admin` / `admin` → **Dashboards → ML Monitoring** (3 dashboards: `01. FastAPI`, `02. Machine Learning` e `03. Engenharia e Runtime`) |

> **Porta do MLflow:** usa `5001` por padrão para evitar conflito com o AirPlay Receiver na porta `5000` do macOS. Para alterar: `MLFLOW_PORT=5000 docker compose up --build`.

### Comandos úteis do Docker

```bash
# Ver logs estruturados em JSON da API em tempo real
docker compose logs -f api

# Ver o bootstrap automático do MLflow
docker compose logs -f mlflow

# Popular os dashboards Grafana com tráfego realístico + feedback de ground truth
uv run python scripts/simulate_traffic.py -n 150 --with-feedback
# Simular Data/Score Drift (PSI crítico) ou Concept Drift (queda de ROC-AUC online)
uv run python scripts/simulate_traffic.py --mode drift -n 120 --with-feedback
uv run python scripts/simulate_traffic.py --mode concept-drift -n 120 --with-feedback

# Parar os serviços mantendo os experimentos do MLflow salvos
docker compose down

# Parar e apagar o volume do MLflow (força novo bootstrap na próxima subida)
docker compose down -v

# Subir apenas o container isolado da API (sem MLflow/Prometheus/Grafana)
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

---

## Estrutura

```text
.
├── .github/workflows/    # CI (ruff, pytest, docker smoke, terraform) e CD AWS (OIDC + ECS)
├── data/
│   ├── raw/              # dataset Telco Customer Churn (versionado para reprodutibilidade)
│   └── processed/        # base limpa gerada pelo pipeline de treino
├── docs/                 # trilha sequencial: ML Canvas, guias auxiliares e Model Card
├── infra/terraform/      # IaC AWS: VPC, ECR imutável, ECS Fargate, ALB, IAM OIDC e alarmes
├── models/               # modelo campeão (.joblib), metadata.json, reference_profile.json e fairness_report.json
├── monitoring/           # Prometheus (scrape + alertas) e 3 dashboards Grafana (FastAPI, ML e Runtime)
├── notebooks/            # experimentação executada (EDA e comparação no MLflow)
├── scripts/              # simulador de tráfego normal e drift para testes nos dashboards
├── src/churn/            # código produtivo modular
│   ├── config.py         # caminhos, variáveis de ambiente, seed global e constantes
│   ├── data.py           # carga, limpeza determinística e split estratificado
│   ├── features.py       # pré-processamento (ColumnTransformer)
│   ├── evaluate.py       # métricas e otimização de threshold na validação
│   ├── train.py          # treino, validação cruzada, MLflow e export do campeão
│   ├── fairness.py       # auditoria de equidade por subgrupo com Fairlearn
│   ├── drift.py          # PSI (Score/Data Drift), PredictionStore SQLite e qualidade online
│   ├── mlflow_boot.py    # bootstrap automático dos experimentos e servidor MLflow
│   ├── predict.py        # carga do modelo campeão e inferência
│   ├── observability.py  # logs JSON, percentis de latência (p50–p99) e Prometheus
│   └── api/              # API FastAPI (/health, /predict, /feedback, /monitoring/drift, /metrics)
│       ├── main.py       # montagem do app, middleware e entry point
│       ├── routes.py     # endpoints HTTP (APIRouter)
│       ├── schemas.py    # contratos Pydantic de entrada/saída e exemplos do Swagger
│       ├── dependencies.py # modelo em memória, PredictionStore e atualização de drift
│       └── middleware.py # latência, X-Request-ID, métricas e logs JSON
├── tests/                # suíte automatizada com pytest (46 testes)
├── Dockerfile            # imagem produtiva isolada (Python 3.12-slim, usuário não-root)
└── docker-compose.yml    # stack completa: API + MLflow + Prometheus + Grafana
```

Notebooks ficam restritos à experimentação; toda lógica produtiva vive em `src/churn/`.

---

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

---

## Execução Local (sem Docker)

Requisitos: Python 3.12 e [uv](https://docs.astral.sh/uv/).

```bash
# Instalar dependências de produção e desenvolvimento
uv sync --extra dev

# Opcional: incluir JupyterLab, Matplotlib e Seaborn para rodar notebooks
uv sync --extra dev --extra notebooks
```

Variáveis de ambiente opcionais estão documentadas em `.env.example`.

### 1. Treinar e visualizar no MLflow local

```bash
# Treinar os 5 modelos, registrar no MLflow e atualizar models/model.joblib
uv run churn-train

# Abrir a interface do MLflow localmente
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Ou usar o comando único que verifica se há runs e já sobe o servidor:

```bash
uv run churn-mlflow
```

Acesse `http://localhost:5001` (experimento `churn-telco`).

### 2. Subir a API localmente

```bash
uv run churn-api
```

Swagger UI disponível em `http://localhost:8000/docs`.

### 3. Exemplos de requisições na API

**Verificar saúde (`GET /health`):**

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

**Prever propensão a churn (`POST /predict`):**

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

**Consultar latência p50/p80/p95/p99 e predições (`GET /metrics/summary`):**

```bash
curl http://localhost:8000/metrics/summary
```

```json
{
  "total_requests": 10,
  "error_requests": 0,
  "error_rate": 0.0,
  "status_counts": { "200": 10 },
  "latency_all_routes": { "avg_ms": 24.5, "p50_ms": 21.8, "p80_ms": 28.4, "p95_ms": 42.1, "p99_ms": 51.0 },
  "latency_predict": { "avg_ms": 26.2, "p50_ms": 22.4, "p80_ms": 29.1, "p95_ms": 43.0, "p99_ms": 51.0 },
  "predictions": {
    "total": 8,
    "predicted_churn_rate": 0.5,
    "by_risk_level": { "alto": 4, "baixo": 4 }
  }
}
```

**Métricas Prometheus (`GET /metrics`):**

```bash
curl http://localhost:8000/metrics
```

### 4. Testes, Lint e Auditoria de Fairness

```bash
uv run pytest
uv run ruff check .
uv run churn-fairness
```

### 5. CI/CD (GitHub Actions) e Infraestrutura AWS (Terraform)

- **CI (`.github/workflows/ci.yml`):** em todo PR/push executa `ruff`, `pytest`, build Docker + *smoke test* real de `/health`, `/predict` e `/metrics`, além de `terraform fmt -check` e `terraform validate`.
- **CD AWS (`.github/workflows/cd-aws.yml`):** autentica via **GitHub OIDC** (sem chaves AWS estáticas), faz push de imagem imutável (`SHA`) no Amazon ECR e realiza deploy no **Amazon ECS Fargate** com *circuit breaker* e rollback automático.
- **Terraform (`infra/terraform/`):** provisiona VPC, ALB, ECS Fargate, Auto Scaling, ECR imutável, IAM de menor privilégio e alarmes CloudWatch (`5xx`, latência **p95 > 250ms** e CPU). Instruções passo a passo em [infra/terraform/README.md](infra/terraform/README.md).

---

## Etapas do Projeto

| Etapa | Foco | Entregável |
| --- | --- | --- |
| 1 | Entendimento e preparação: ML Canvas, EDA, métricas, baseline logístico | `docs/ml_canvas.md`, `notebooks/eda.ipynb`, baseline |
| 2 | Modelagem: Random Forest, MLPClassifier, validação cruzada, MLflow | `notebooks/baseline_mlflow.ipynb`, `models/model.joblib` |
| 3 | Engenharia: refatoração em `src/churn/`, `pytest`, FastAPI, observabilidade e Docker | Pacote modular, API, Prometheus/Grafana, `Dockerfile` |
| 4 | Documentação: Model Card, README final, vídeo STAR | `docs/model_card.md`, `README.md` |

## Reprodutibilidade

- Seed global fixada em `churn.config.SEED` (`42`), aplicada via `set_seed()`.
- Dependências travadas em `uv.lock` (Python `3.12`).
- Dataset bruto, base tratada e modelo campeão versionados; experimentos MLflow populados automaticamente no Docker Compose.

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
8. [Arquitetura AWS e CI/CD](docs/arquitetura_aws_e_cicd.md) — diagrama AWS, inventário de recursos Terraform (VPC, ECR, ECS Fargate, ALB, IAM OIDC, CloudWatch), GitHub Actions e FinOps *(Etapa 3 / Cloud)*
9. [Governança e Fairlearn](docs/governanca_e_fairness.md) — auditoria de equidade (`gender` e `SeniorCitizen`), métricas Fairlearn e estratégias de mitigação *(Etapa 4)*
10. [Model Card](docs/model_card.md) — resultados finais do campeão, limitações e vieses *(Etapa 4)*
