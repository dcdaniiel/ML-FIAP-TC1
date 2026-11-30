# Modelos, validação cruzada e rastreamento (Etapa 2)

Um bom experimento de Machine Learning não testa apenas um algoritmo sofisticado: ele começa por um **piso (chute)**, constrói um **baseline simples**, compara **famílias diferentes de modelos** sob o mesmo protocolo de validação e registra cada tentativa de forma reprodutível.

## Mapa das famílias de modelos comparadas

```mermaid
flowchart LR
    M[Classificação binária<br/>Scikit-Learn] --> D[Piso<br/>DummyClassifier]
    M --> L[Linear<br/>LogisticRegression]
    M --> T[Árvores e Ensembles<br/>DecisionTree / RandomForest / Boosting]
    M --> N[Rede Neural<br/>MLPClassifier]
```

---

## 1. Famílias de modelos e suas variações

### 1.1 Piso (`DummyClassifier`)

Estabelece a nota mínima que qualquer modelo útil precisa superar.

| Estratégia (`strategy`) | O que faz | Quando usar |
| --- | --- | --- |
| **`most_frequent`** | Prevê sempre a classe mais comum (`0` = fica) | Referência direta de acurácia em bases desbalanceadas (aqui: 73,5% de acurácia e recall 0) |
| **`stratified`** | Sorteia classes mantendo a proporção do treino | Referência aleatória com recall > 0 |
| **`prior`** | Retorna sempre a probabilidade média da classe positiva | Referência para métricas probabilísticas (`log_loss`, `PR-AUC`) |

### 1.2 Modelo linear (`LogisticRegression`)

Aprende uma combinação linear das features e aplica a função sigmoide para estimar a probabilidade de churn. É o **baseline clássico** para dados tabulares.

| Variação / Hiperparâmetro | Efeito | Quando usar |
| --- | --- | --- |
| **Regularização L2 (padrão) vs. L1** | L2 encolhe coeficientes (bom com colinearidade como `tenure × TotalCharges`); L1 zera features irrelevantes | L2 como padrão; L1 quando busca seleção de variáveis |
| **Parâmetro `C`** | Inverso da força de regularização (`C` menor = modelo mais simples) | Controlar overfitting em muitas features |
| **`class_weight="balanced"`** | Aumenta o peso dos erros na classe minoritária (churn) | Elevar recall sem alterar o corte padrão de 0,5 (nesta base: recall sobe de 54,4% para 80,1%, com queda de precision) |
| **Escala (`StandardScaler`)** | Garante convergência rápida e coeficientes comparáveis | Sempre recomendada em modelos lineares |

**Força:** rápido, bem calibrado e altamente interpretável pelos coeficientes.  
**Limite:** captura apenas relações lineares entre as features e o log-odds do alvo (a menos que sejam criadas interações manualmente).

### 1.3 Árvores de decisão e Ensembles

Árvores dividem os dados em regras sequenciais (`se Contract == Month-to-month e tenure <= 12...`), capturando interações não-lineares automaticamente e **sem exigir padronização numérica**.

| Algoritmo | Princípio | Pontos fortes | Principal risco |
| --- | --- | --- | --- |
| **`DecisionTreeClassifier`** | Uma única árvore | Regras fáceis de visualizar | Alta variância; decora o treino se não limitar profundidade |
| **`RandomForestClassifier`** | **Bagging:** centenas de árvores independentes em amostras bootstrap + subconjunto de features | Robusto, reduz variância, ótimo desempenho tabular com pouco tuning | Pode sobreajustar se `max_depth=None` e `min_samples_leaf=1` |
| **`GradientBoosting` / `HistGradientBoosting`** | **Boosting:** árvores sequenciais onde cada árvore corrige o erro das anteriores | Frequentemente o estado da arte em dados tabulares | Mais sensível a hiperparâmetros (`learning_rate`, profundidade) e ruído |

**Hiperparâmetros-chave de controle de overfitting no Random Forest:**
- `n_estimators`: mais árvores estabilizam a média (ex.: `300`).
- `max_depth`: limita a profundidade máxima de cada árvore (ex.: `8`).
- `min_samples_leaf`: impede folhas com poucos exemplos isolados (ex.: `5`).

### 1.4 Rede neural tabular (`MLPClassifier`)

*Multi-Layer Perceptron* com camadas densas totalmente conectadas, ativação não-linear (ReLU) e otimizador estocástico (Adam).

| Hiperparâmetro | Papel | Boas práticas em bases médias (~7k linhas) |
| --- | --- | --- |
| **`hidden_layer_sizes`** | Quantidade de camadas e neurônios | Arquiteturas compactas como `(64,)` evitam memorização; redes profundas demais tendem a superajustar |
| **`alpha`** | Regularização L2 nos pesos | Valores como `1e-2` suavizam pesos e melhoram generalização |
| **`early_stopping=True`** | Separa parte do treino para parar quando a validação deixa de melhorar | Essencial para evitar overfitting por excesso de épocas |
| **`StandardScaler`** | Normalização obrigatória das entradas | Sem escala, o gradiente oscila e a convergência degrada |

---

## 2. Estratégias de validação cruzada

Avaliar em um único split de validação pode depender da sorte do sorteio. A **validação cruzada** mede média e desvio padrão do desempenho em várias partições dentro do conjunto de treino.

```mermaid
flowchart TB
    T["Treino (5.634 clientes)"] --> F1["Fold 1: valida | Folds 2..5: treinam"]
    T --> F2["Fold 2: valida | Folds 1,3..5: treinam"]
    T --> F3["... até Fold 5"]
    F1 --> R["Média ± desvio padrão<br/>(seleção do campeão)"]
    F2 --> R
    F3 --> R
```

| Estratégia | Como divide | Quando usar |
| --- | --- | --- |
| **`KFold`** | Divide em *k* partes de mesmo tamanho | Regressão ou classificação perfeitamente balanceada |
| **`StratifiedKFold`** | Mantém a proporção exata das classes em cada fold | **Padrão para classificação binária/desbalanceada (churn)** |
| **`RepeatedStratifiedKFold`** | Repete o `StratifiedKFold` com várias sementes | Bases pequenas (< 2.000 linhas) para reduzir variância da estimativa |
| **`GroupKFold`** | Mantém todos os registros de um mesmo grupo no mesmo fold | Múltiplas observações por cliente/unidade |
| **`TimeSeriesSplit`** | Janelas crescentes respeitando a ordem temporal | Séries temporais e previsão futura |

**Diagnóstico de overfitting e underfitting:** usando `cross_validate(..., return_train_score=True)`, comparamos sempre a nota de treino ao lado da nota de validação:
- **Underfitting:** treino baixo e validação baixa (próximos do `DummyClassifier`).
- **Overfitting:** treino muito alto e validação bem mais baixa (gap grande).
- **Boa generalização:** treino e validação próximos e bem acima do piso.

---

## 3. Ajuste de corte (*threshold*) sem vazamento

A seleção do modelo usa métricas independentes de corte (`ROC-AUC`, `PR-AUC`). Depois que o campeão é escolhido, o **corte de decisão** (que transforma probabilidade em `True/False`) precisa refletir o problema de negócio (onde perder um churn custa mais caro do que um alarme falso).

```mermaid
flowchart LR
    A["Treino (X_train, y_train)"] --> B["cross_val_predict<br/>probabilidades out-of-fold"]
    B --> C["Testa cortes (0,15..0,80)<br/>maximiza F1 ou F2"]
    C --> D["Corte ótimo escolhido<br/>(ex.: 0,35)"]
    D --> E["Avaliação única no teste<br/>e salvamento em metadata.json"]
```

```python
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from churn.evaluate import find_best_threshold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_proba = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
optimal_threshold, best_cv_f1 = find_best_threshold(y_train, oof_proba, beta=1.0)
```

---

## 4. Rastreamento de experimentos (MLflow)

Sem rastreamento, rapidamente se perde qual combinação de hiperparâmetros, pré-processamento e semente gerou o modelo salvo.

| Abordagem | Prós | Contras |
| --- | --- | --- |
| **Planilha / texto manual** | Zero setup | Propensa a erro humano; não versiona artefatos nem assinatura |
| **Logs estruturados** | Automatizável | Difícil de comparar visualmente dezenas de execuções |
| **MLflow (local SQLite + `mlruns/`)** | Registra parâmetros, métricas de CV/teste, assinatura, exemplo de entrada, modelo serializado e tags; interface web comparativa | Pequeno custo inicial de configuração |

No MLflow 3+, a serialização padrão do `mlflow.sklearn.log_model` usa `skops` (mais segura que `pickle` puro), exigindo listar explicitamente os tipos internos confiáveis de árvores (`sklearn.tree._tree.Tree`) e do otimizador do MLP (`sklearn.neural_network._stochastic_optimizers.AdamOptimizer`).

---

## Neste projeto (Telco Customer Churn)

Todos os 5 modelos foram avaliados sob o mesmo `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` em `src/churn/train.py` e registrados no experimento `churn-telco`:

| Modelo | Família | Escala numérica | ROC-AUC (CV) | PR-AUC (CV) | ROC-AUC (Teste) | PR-AUC (Teste) | Overfitting (Δ Acc) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`random_forest` (campeão)** | Árvore / Ensemble | `passthrough` | **0,848** | **0,663** | **0,842** | **0,655** | 0,024 |
| `logistic_regression` | Linear | `StandardScaler` | 0,846 | 0,662 | 0,842 | 0,634 | 0,000 |
| `logistic_regression_balanced` | Linear (`class_weight`) | `StandardScaler` | 0,846 | 0,660 | 0,842 | 0,633 | 0,014 |
| `mlp_classifier` | Rede neural `(64,)` | `StandardScaler` | 0,845 | 0,653 | 0,842 | 0,635 | 0,013 |
| `dummy_most_frequent` | Piso | `StandardScaler` | 0,500 | 0,265 | 0,500 | 0,265 | 0,000 |

- **Seleção:** `random_forest` venceu na validação cruzada tanto em `cv_roc_auc` (0,848) quanto em `cv_pr_auc` (0,663), mantendo o melhor `test_pr_auc` (0,655) e baixo overfitting (0,024).
- **Corte calibrado:** `0,35` (escolhido *out-of-fold* no treino), elevando o recall no teste de **51,9%** para **71,1%** e o F1 de **0,586** para **0,621**.
- **Artefatos gerados:** `models/model.joblib`, `models/metadata.json` e runs registrados em `mlflow.db` (reproduzíveis via `uv run churn-train` e visualizáveis via `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`).
