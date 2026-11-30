# Documentação do Projeto (Trilha Sequencial)

Este diretório reúne os documentos oficiais do desafio (**ML Canvas** e **Model Card**) e os **materiais auxiliares técnicos** que explicam as variações e decisões tomadas ao longo de cada etapa do projeto.

```mermaid
flowchart LR
    D1["1. ML Canvas<br/>Etapa 1"] --> D2["2. EDA e Preparação<br/>Etapa 1"]
    D2 --> D3["3. Formas de Encoding<br/>Etapa 1"]
    D3 --> D4["4. Seleção de Features<br/>Etapas 1 e 2"]
    D4 --> D5["5. Métricas de Avaliação<br/>Etapas 1 e 2"]
    D5 --> D6["6. Modelos e Validação<br/>Etapa 2"]
    D6 --> D7["7. Engenharia, API e Docker<br/>Etapa 3"]
    D7 --> D8["8. Arquitetura AWS e CI/CD<br/>Etapa 3 / Cloud"]
    D8 --> D9["9. Governança e Fairlearn<br/>Etapa 4"]
    D9 --> D10["10. Model Card<br/>Etapa 4"]
```

## Ordem de leitura recomendada

| # | Etapa | Documento | Tipo | O que cobre |
| :---: | :---: | --- | --- | --- |
| 1 | 1 | [ML Canvas](ml_canvas.md) | Entregável | Formulação de negócio, stakeholders, tarefa de ML, métricas e avaliação offline/online |
| 2 | 1 | [EDA e preparação de dados](eda_e_preparacao_de_dados.md) | Material auxiliar | Camadas da EDA, ausentes, outliers, escala (`StandardScaler` vs. `passthrough`), splits e prevenção de *data leakage* |
| 3 | 1 | [Formas de encoding](formas_de_encoding.md) | Material auxiliar | 6 grupos de encoding categórico com exemplos de código e guia de escolha |
| 4 | 1–2 | [Seleção de features](selecao_de_features.md) | Material auxiliar | Métodos Filter, Wrapper, Embedded e *Permutation Importance*, ranking real do campeão e hipóteses de poda |
| 5 | 1–2 | [Métricas de avaliação](metricas_de_avaliacao.md) | Material auxiliar | Matriz de confusão, métricas técnicas vs. negócio, corte de decisão e 8 cenários de negócio |
| 6 | 2 | [Modelos e validação](modelos_e_validacao.md) | Material auxiliar | `DummyClassifier`, `LogisticRegression`, `RandomForest`, `MLPClassifier`, validação cruzada, corte *out-of-fold* e MLflow |
| 7 | 3 | [Engenharia, API e Docker](engenharia_api_e_docker.md) | Material auxiliar | Layout `src/`, serialização (`joblib`, `skops`, `ONNX`), testes de ML, FastAPI, observabilidade (p50–p99, Prometheus/Grafana) e Docker |
| 8 | 3 / Cloud | [Arquitetura AWS e CI/CD](arquitetura_aws_e_cicd.md) | Material auxiliar | Diagrama AWS, inventário Terraform (VPC, ECR, ECS Fargate, ALB, IAM OIDC, CloudWatch), GitHub Actions e FinOps |
| 9 | 4 | [Governança e Fairlearn](governanca_e_fairness.md) | Material auxiliar | Métricas de equidade (`MetricFrame`, DP, Equalized Odds, Equal Opportunity), auditoria real de `gender` e `SeniorCitizen` e mitigação |
| 10 | 4 | [Model Card](model_card.md) | Entregável | Métricas finais do modelo campeão, justificativa da escolha, limitações e considerações éticas |
