# Documentação do Projeto (Trilha Sequencial)

Este diretório reúne os documentos oficiais do desafio (**ML Canvas** e **Model Card**) e os **materiais auxiliares técnicos** que explicam as variações e decisões tomadas ao longo de cada etapa do projeto.

```mermaid
flowchart LR
    D1["1. ML Canvas<br/>Etapa 1"] --> D2["2. EDA e Preparação<br/>Etapa 1"]
    D2 --> D3["3. Formas de Encoding<br/>Etapa 1"]
    D3 --> D4["4. Métricas de Avaliação<br/>Etapas 1 e 2"]
    D4 --> D5["5. Modelos e Validação<br/>Etapa 2"]
    D5 --> D6["6. Engenharia, API e Docker<br/>Etapa 3"]
    D6 --> D7["7. Model Card<br/>Etapa 4"]
```

## Ordem de leitura recomendada

| # | Etapa | Documento | Tipo | O que cobre |
| :---: | :---: | --- | --- | --- |
| 1 | 1 | [ML Canvas](ml_canvas.md) | Entregável | Formulação de negócio, stakeholders, tarefa de ML, métricas e avaliação offline/online |
| 2 | 1 | [EDA e preparação de dados](eda_e_preparacao_de_dados.md) | Material auxiliar | Camadas da EDA, ausentes, outliers, escala (`StandardScaler` vs. `passthrough`), splits e prevenção de *data leakage* |
| 3 | 1 | [Formas de encoding](formas_de_encoding.md) | Material auxiliar | 6 grupos de encoding categórico com exemplos de código e guia de escolha |
| 4 | 1–2 | [Métricas de avaliação](metricas_de_avaliacao.md) | Material auxiliar | Matriz de confusão, métricas técnicas vs. negócio, corte de decisão e 8 cenários de negócio |
| 5 | 2 | [Modelos e validação](modelos_e_validacao.md) | Material auxiliar | `DummyClassifier`, `LogisticRegression`, `RandomForest`, `MLPClassifier`, validação cruzada, corte *out-of-fold* e MLflow |
| 6 | 3 | [Engenharia, API e Docker](engenharia_api_e_docker.md) | Material auxiliar | Layout `src/`, serialização (`joblib`, `skops`, `ONNX`), testes de ML, FastAPI e containerização |
| 7 | 4 | [Model Card](model_card.md) | Entregável | Métricas finais do modelo campeão, justificativa da escolha, limitações e considerações éticas |
