# Engenharia de software, API de inferência e Docker (Etapa 3)

Um modelo treinado em notebook só gera valor quando é empacotado com engenharia de software confiável, testado automaticamente e exposto para consumo por outros sistemas. Este guia resume as principais variações arquiteturais da Etapa 3 — da refatoração para `src/` ao empacotamento em container Docker.

## Da experimentação para produção

```mermaid
flowchart LR
    N[Notebooks<br/>EDA e protótipo] -->|refatoração| S[Pacote src/churn/<br/>módulos puros]
    S -->|pytest + ruff| Q[Qualidade garantida]
    S -->|joblib + metadata.json| A[Artefato versionado]
    A --> API[FastAPI<br/>/health e /predict]
    API --> D[Docker<br/>imagem reprodutível]
```

---

## 1. Estruturação de código e reprodutibilidade

| Decisão | Variações comuns | Escolha recomendada e por quê |
| --- | --- | --- |
| **Layout do repositório** | Scripts soltos na raiz vs. pacote em `src/<pkg>/` | **`src/` layout:** evita imports acidentais da pasta atual e garante que os testes validem o pacote instalado |
| **Gerenciamento de dependências** | `requirements.txt` manual vs. `pyproject.toml` + lockfile (`uv.lock` / `poetry.lock`) | **`pyproject.toml` + `uv.lock`:** trava versões exatas de dependências diretas e transitivas e define entrypoints (`churn-train`, `churn-api`) |
| **Separação de responsabilidades** | Um único script gigante vs. módulos especializados (`config`, `data`, `features`, `evaluate`, `train`, `predict`, `api`) | **Módulos pequenos com funções puras:** cada etapa pode ser testada e reutilizada isoladamente (inclusive pelos notebooks) |
| **Reprodutibilidade** | Seeds espalhadas vs. seed centralizada (`SEED = 42` + `set_seed()`) | **Seed global centralizada:** mesma divisão e mesmos pesos a cada execução |

---

## 2. Serialização de modelos (como salvar o campeão)

Salvar **o `Pipeline` completo** (pré-processamento + estimador) em vez de apenas o modelo evita desalinhamento entre treino e inferência (*training-serving skew*).

| Formato | Prós | Contras | Quando usar |
| --- | --- | --- | --- |
| **`joblib`** (com compressão) | Padrão do ecossistema Scikit-Learn; rápido com arrays NumPy; `compress=3` reduz bastante o tamanho em disco (aqui: 6,5 MB → 1,9 MB) | Dependente da versão do Python/Scikit-Learn; só carregar arquivos confiáveis | APIs Python/FastAPI com ambiente travado por lockfile e Docker |
| **`pickle`** | Nativo do Python | Mais lento e maior para arrays grandes; mesmas restrições de segurança | Objetos Python simples |
| **`skops`** | Formato seguro com auditoria de tipos permitidos (padrão no MLflow 3+) | Exige declarar explicitamente tipos internos de alguns estimadores | Registro de artefatos no MLflow e compartilhamento seguro |
| **`ONNX`** | Independente de linguagem (roda em C++, Java, Go, Rust) e alta performance | Conversão extra; nem todo pré-processador customizado converte direto | Latência ultrabaixa ou times que não servem em Python |

**Padrão complementar (`metadata.json`):** guardar fora do `.joblib` informações legíveis por humanos e sistemas — nome do campeão, `optimal_threshold`, métricas de CV/teste, data de treino e lista de features.

---

## 3. Estratégias de testes automatizados em ML

Testar código de ML exige separar **testes de engenharia** (determinísticos e rápidos) de **avaliação estatística** (validação cruzada e teste holdout).

| Camada de teste | O que valida | Como evitar fragilidade |
| --- | --- | --- |
| **Dados (`test_data.py`)** | Tipos, remoção de `customerID`, preenchimento de `TotalCharges`, estratificação do split e funcionamento sem coluna alvo | Usar fixture sintética (`conftest.py`) fiel ao schema real |
| **Features (`test_features.py`)** | Cobertura de todas as colunas e tolerância a categorias inéditas em produção (ex.: `PaymentMethod = "Pix"`) | Testar transformação com valor desconhecido sem `NaN` |
| **Métricas e treino (`test_evaluate.py`, `test_train.py`)** | Comportamento do corte (`threshold`), `find_best_threshold`, presença das famílias Linear/Árvore/MLP, escala seletiva e log no MLflow | Usar `tmp_path` + `monkeypatch` para isolar o banco SQLite de teste |
| **Inferência (`test_predict.py`)** | Carga do modelo, erro claro quando arquivo não existe, faixas de risco, inferência individual e em lote, erro em coluna faltante | Treinar modelo leve em memória ou usar artefato temporário |
| **Contrato da API (`test_api.py`)** | `GET /health` (200), `POST /predict` válido (200 e ordenação coerente alto vs. baixo risco), payload inválido (422) e modelo ausente (503) | `fastapi.testclient.TestClient` sem precisar abrir porta de rede |

---

## 4. Arquitetura da API de inferência

### Padrões de exposição de modelos

| Padrão | Latência | Quando usar |
| --- | --- | --- |
| **API REST síncrona (FastAPI)** | Milissegundos por cliente | Integração em tempo real com CRM, atendimento ou portais web |
| **Inferência em lote (*batch*)** | Minutos (agendada) | Escoragem mensal/semanal de toda a carteira para campanhas de e-mail |
| **Fila assíncrona (SQS / RabbitMQ + workers)** | Segundos | Alto volume com picos de tráfego ou modelos pesados (DL/LLM) |

### Boas práticas aplicadas na API FastAPI

```mermaid
flowchart LR
    C[Cliente / CRM] -->|JSON| P[Pydantic v2<br/>valida tipos e categorias]
    P -->|422 se inválido| C
    P -->|válido| L[Cache em memória<br/>lru_cache]
    L -->|503 se ausente| C
    L --> M[Pipeline campeão<br/>predict_proba + threshold]
    M -->|200 JSON| C
```

- **Validação estrita na borda (Pydantic v2):** garante tipos numéricos (`ge=0`) e domínios categóricos (`Literal[...]`) antes de tocar no modelo, gerando documentação interativa automática em `/docs`.
- **Carregamento em cache (`@lru_cache`):** evita reler `models/model.joblib` do disco a cada requisição, reduzindo a latência de centenas para poucos milissegundos.
- **Healthcheck informativo (`GET /health`):** retorna versão da API e se o modelo está carregado (`model_loaded`), permitindo *readiness/liveness probes* em Docker, Kubernetes ou serviços gerenciados de nuvem.
- **Falha explícita (`HTTP 503`):** se o artefato do modelo não estiver disponível, a API responde `503 Service Unavailable` com mensagem acionável em vez de `500` genérico.

---

## 5. Observabilidade em produção: logs, latência (p50–p99), Prometheus e Grafana

Colocar uma API de ML em produção exige responder rapidamente a quatro perguntas operacionais: **a API está no ar?**, **quão rápida está na cauda?**, **está errando?** e **os scores de churn estão sofrendo drift?**

```mermaid
flowchart LR
    C[Cliente / Swagger] --> API["FastAPI (:8000)<br/>X-Request-ID + X-Process-Time-Ms"]
    API -->|stdout JSON| LOG["Logs estruturados<br/>(Docker / Loki / CloudWatch)"]
    API -->|/metrics| PROM["Prometheus (:9090)<br/>scrape a cada 5s"]
    PROM --> GRAF["Grafana (:3000)<br/>p50, p80, p95, p99 e drift"]
    API -->|/metrics/summary| SUM["Resumo JSON<br/>p50, p80, p95, p99"]
```

### Por que medir percentis (p50, p80, p95, p99) em vez de apenas média?

A **média** esconde picos de lentidão causados por *garbage collection*, carga inicial do modelo ou concorrência. Os percentis mostram a experiência real dos usuários:

| Percentil | Significado | Uso operacional |
| --- | --- | --- |
| **p50 (mediana)** | Metade das requisições termina abaixo desse tempo | Tempo típico de inferência |
| **p80** | 80% das requisições ficam abaixo desse limite | Visão da maioria dos chamados sob carga moderada |
| **p95** | Apenas 5% das requisições passam desse tempo | Principal indicador de SLA para APIs síncronas |
| **p99** | 99% das requisições ficam abaixo (cauda longa) | Detecta travamentos pontuais, saturação de CPU ou cold start |

### Sinais instrumentados na API (`src/churn/observability.py`)

| Pilar | Implementação | O que permite diagnosticar |
| --- | --- | --- |
| **Logs JSON (`stdout`)** | Eventos `model_loaded`, `model_load_failed`, `prediction_served` e `http_request` com `request_id`, `duration_ms` e sem PII | Investigação de falhas (`503`, `422`) e correlação ponta a ponta via `X-Request-ID` |
| **Swagger / OpenAPI (`/docs` e `/redoc`)** | Endpoints agrupados por tags (`Operação`, `Inferência`, `Observabilidade`) e exemplos prontos (`alto_risco`, `baixo_risco`) | Validação interativa de contrato e integração rápida com times consumidores |
| **Prometheus (`/metrics` + `alerts.yml`)** | Métricas HTTP (RED + saturação + payload), ML (latência pura, score drift, data drift de `tenure`/`MonthlyCharges`/`Contract`/`InternetService`, benchmark offline) e processo Python + 5 regras de alerta | Alertas de indisponibilidade, latência p95 > 250ms, erros 5xx > 5% e *score drift* |
| **Resumo instantâneo (`/metrics/summary`)** | Janela deslizante em memória (`LatencyTracker`) | Consulta direta de `p50_ms`, `p80_ms`, `p95_ms`, `p99_ms`, taxa de erro e risco sem depender de ferramentas externas |
| **Grafana (`monitoring/grafana/dashboards/`)** | **3 dashboards de produção** pré-provisionados na pasta `ML Monitoring`: `01. FastAPI` (9 painéis), `02. Machine Learning` (12 painéis) e `03. Engenharia e Runtime` (8 painéis) | Separação clara entre SLA da API, saúde/drift do modelo e recursos do container (CPU, RSS, GC, FDs) |

---

## 6. Containerização, isolamento com Docker e caminhos de deploy

O container empacota Python, dependências exatas (`uv.lock`), código (`src/`) e modelo campeão (`models/`), eliminando o problema de *"na minha máquina funciona"*.

| Prática no `Dockerfile` | Benefício |
| --- | --- |
| **Imagem base slim (`python:3.12-slim`)** | Reduz superfície de ataque e tamanho da imagem |
| **Instalação em camadas (`pyproject.toml` + `uv.lock` antes de `src/`)** | Reaproveita cache do Docker quando apenas o código muda |
| **`.dockerignore` rigoroso** | Impede copiar `.git`, `.venv`, `notebooks/`, `mlruns/` e `data/` para dentro da imagem |
| **Usuário não-root (`appuser`)** | Boa prática de segurança em produção |
| **`HEALTHCHECK` nativo em `/health`** | Permite ao Docker/orquestrador detectar falhas automaticamente |

### Deploy em nuvem com Terraform IaC e CI/CD

Este repositório inclui a infraestrutura como código completa em `infra/terraform/` e os pipelines automatizados em `.github/workflows/`:

- **CI (`.github/workflows/ci.yml`):** roda em todo PR e push em `main` — `ruff check`, `pytest`, build Docker + *smoke test* ao vivo (`/health`, `/predict`, `/metrics`, `/metrics/summary`) e `terraform fmt/validate`.
- **CD AWS via OIDC (`.github/workflows/cd-aws.yml`):** autentica na AWS sem chaves estáticas (`id-token: write`), publica imagem **imutável** no Amazon ECR (`scan_on_push = true`) com a tag do SHA do commit e faz deploy no **Amazon ECS Fargate** com *deployment circuit breaker* e rollback automático.
- **Terraform (`infra/terraform/`):** provisiona VPC em 2 AZs, Security Groups isolados (tasks só aceitam tráfego do ALB), Amazon ECR, ECS Fargate + ALB + Auto Scaling (70% CPU), IAM de menor privilégio (com proteção *confused deputy* e `iam:PassRole` escopado) e alarmes CloudWatch (5xx, latência p95 > 250ms e CPU > 85%).
- **Outras nuvens compatíveis com o mesmo `Dockerfile`:** Google Cloud Run (GCP) e Azure Container Apps (Azure).

---

## Neste projeto (Telco Customer Churn)

| Componente | Arquivo | Papel |
| --- | --- | --- |
| **Drift e qualidade online** | `src/churn/drift.py`, `models/reference_profile.json` | Calcula PSI (Score + Data Drift) sobre janela persistida em SQLite, fecha o loop de *ground truth* via `POST /feedback` e expõe `ROC-AUC`, `PR-AUC`, `Recall`, `F1` e `Brier` reais em `/monitoring/drift` e Prometheus |
| **Observabilidade** | `src/churn/observability.py` | Logs JSON (`stdout`), percentis `p50`/`p80`/`p95`/`p99` (`/metrics/summary`) e métricas Prometheus (`/metrics`) |
| **Inferência** | `src/churn/predict.py` | Carrega `models/model.joblib` e `models/metadata.json`, normaliza colunas, calcula probabilidade e classifica em risco `baixo`, `médio` ou `alto` |
| **API REST** | `src/churn/api/` (`main.py`, `routes.py`, `schemas.py`, `dependencies.py`, `middleware.py`) | Expõe `/health`, `/predict`, `/metrics`, `/metrics/summary` e Swagger (`/docs`) com exemplos de alto e baixo risco |
| **Testes** | `tests/test_*.py` | 46 testes automatizados (`pytest`) + linter (`ruff check .`) cobrindo dados, features, métricas, treino, bootstrap MLflow, inferência, API e observabilidade |
| **Container e monitoramento** | `Dockerfile`, `docker-compose.yml`, `monitoring/` | Stack isolada (`churn-net`) com API (`:8000`), MLflow UI (`:5001`, bootstrap automático), Prometheus (`:9090`) e Grafana (`:3000`) |
