# Seleção de features: métodos, critérios e decisões

Nem toda coluna disponível na base ajuda o modelo a generalizar. **Seleção de features** é o processo de escolher quais variáveis entram no treinamento para reduzir ruído, evitar *overfitting*, simplificar a inferência em produção e melhorar a interpretabilidade.

## Mapa dos métodos de seleção

```mermaid
flowchart LR
    FS[Seleção de features] --> D[Domínio e limpeza<br/>IDs, constantes, vazamento]
    FS --> F[Filter<br/>antes do modelo]
    FS --> W[Wrapper<br/>testa subconjuntos]
    FS --> E[Embedded<br/>durante o treino]
    FS --> P[Pós-treino<br/>Permutation / SHAP]
    F --> F1[Variância, Correlação<br/>Qui-quadrado, Mutual Info]
    W --> W1[RFE / RFECV<br/>Forward / Backward]
    E --> E1[Regularização L1/L2<br/>Impureza em árvores]
    P --> P1[Permutation Importance<br/>SHAP values]
```

**Regra contra vazamento (*data leakage*):** qualquer seleção de features que olhe para o alvo (`Churn`) deve ser executada **somente no treino** (ou dentro de cada fold da validação cruzada). Selecionar variáveis na base inteira antes do split infla artificialmente a nota no teste.

---

## 1. Camada 0: Critérios de domínio e higiene de dados

Antes de qualquer método estatístico, removem-se colunas que sabidamente prejudicam ou invalidam o modelo:

| Tipo de coluna | Exemplo | Ação | Motivo |
| --- | --- | --- | --- |
| **Identificador único** | `customerID` | Remover | Cada linha tem um valor distinto; vira memorização pura (*overfitting*) |
| **Coluna constante** | Mesmo valor em 100% das linhas | Remover | Variância zero; não separa classes |
| **Variável de vazamento (*target leakage*)** | `data_cancelamento`, `motivo_churn` | Remover | Só existe depois que o cliente já cancelou |
| **Atributo sensível proibido** | Conforme política/regulação | Avaliar com cuidado | Risco ético/legal se usado para decisões restritivas |

---

## 2. Comparação das famílias de seleção de features

| Família | Como funciona | Prós | Contras | Quando usar |
| --- | --- | --- | --- | --- |
| **Filter** (`VarianceThreshold`, correlação, `chi2`, `mutual_info_classif`) | Pontua cada feature individualmente antes de treinar | Muito rápido; independente do algoritmo | Ignora interações entre variáveis | Bases com centenas/milhares de colunas para triagem inicial |
| **Wrapper** (`RFE`, `RFECV`, `SequentialFeatureSelector`) | Treina o modelo repetidamente com subconjuntos diferentes | Considera interações reais do modelo escolhido | Alto custo computacional; risco de sobreajuste à validação | Quando precisa reduzir drasticamente o número de inputs da API |
| **Embedded** (L1/Lasso, L2/Ridge, árvores/Random Forest) | A seleção acontece dentro do próprio ajuste do modelo | Rápido, considera interações e se integra ao `Pipeline` | Depende do algoritmo escolhido | **Padrão prático em bases tabulares pequenas/médias (< 100 colunas)** |
| **Pós-treino** (`permutation_importance`, SHAP) | Mede quanto a métrica de validação cai ao embaralhar cada feature | Agnóstico ao modelo; corrige viés do Gini por numéricas contínuas | Exige modelo já treinado e conjunto de validação separado | Auditoria de relevância e validação antes de podar colunas |

---

## 3. Como funciona o *Permutation Importance* (e por que complementa o Gini)

Árvores (`RandomForestClassifier`) calculam `feature_importances_` pela redução média de impureza (Gini) durante o treino. Esse método tem um viés conhecido: **favorece variáveis numéricas contínuas** (como `tenure`, `TotalCharges`, `MonthlyCharges`), pois oferecem dezenas de pontos de corte possíveis.

Já o `permutation_importance` embaralha uma coluna por vez no **conjunto de validação** e mede quanto o `ROC-AUC` cai:
- Queda grande → a coluna carrega sinal indispensável.
- Queda próxima de zero (ou negativa) → a coluna é redundante ou pouco informativa.

```python
from sklearn.inspection import permutation_importance

perm = permutation_importance(
    pipeline,
    X_val,
    y_val,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
)
```

---

## 4. Redundância e colinearidade

Duas situações frequentes em bases tabulares de negócio:

1. **Colinearidade entre numéricas:** na Telco, `TotalCharges ≈ tenure × MonthlyCharges` (`r = 0,83` com `tenure`). Em árvores isso quase não afeta a predição; em regressão logística, a regularização **L2** distribui os pesos entre as variáveis correlacionadas sem instabilizar o ajuste.
2. **Redundância estrutural em categóricas:** seis colunas (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) repetem a categoria `"No internet service"`, que replica `InternetService == "No"`. Da mesma forma, `drop="if_binary"` no `OneHotEncoder` já evita duplicar colunas binárias (`Yes`/`No`).

---

## Neste projeto (Telco Customer Churn)

### Decisões tomadas

1. **Remoção determinística:** `customerID` sai em `clean()` (`src/churn/data.py`).
2. **Manutenção das 19 features de domínio:** 4 numéricas + 15 categóricas declaradas em `src/churn/features.py`, resultando em **40 colunas codificadas** após `OneHotEncoder(drop="if_binary")` para 5.634 clientes de treino (~141 exemplos por feature — proporção saudável que não exige poda agressiva).
3. **Seleção *embedded* nos modelos:** regularização L2 na Regressão Logística e no `MLPClassifier`; cortes por impureza com controle de profundidade (`max_depth=8`, `min_samples_leaf=5`) no `RandomForestClassifier` campeão.

### Importância real das features no modelo campeão (`RandomForestClassifier`)

#### Visão 1 — Impureza de Gini no pipeline treinado (Top 8 de 40 colunas codificadas ≈ 70% do peso)

| Posição | Feature codificada | Importância (Gini) |
| :---: | --- | ---: |
| 1 | `Contract_Month-to-month` | 0,1460 |
| 2 | `tenure` | 0,1337 |
| 3 | `TotalCharges` | 0,1055 |
| 4 | `MonthlyCharges` | 0,0703 |
| 5 | `OnlineSecurity_No` | 0,0670 |
| 6 | `TechSupport_No` | 0,0596 |
| 7 | `InternetService_Fiber optic` | 0,0592 |
| 8 | `PaymentMethod_Electronic check` | 0,0566 |

Menor peso no Gini: `PhoneService_Yes` (0,0027), `MultipleLines_No phone service` (0,0028) e as flags repetidas `*_No internet service` (0,0046–0,0055).

#### Visão 2 — *Permutation Importance* na validação (queda de `ROC-AUC`, 10 repetições, dentro do treino)

| Faixa | Features originais | Queda média de ROC-AUC | Leitura prática |
| --- | --- | ---: | --- |
| **Drivers principais** | `Contract` (0,0544), `InternetService` (0,0215), `tenure` (0,0193) | 0,019 – 0,054 | Pilares da propensão a churn; confirmam a EDA |
| **Sinal complementar** | `TotalCharges` (0,0070), `OnlineSecurity` (0,0064), `MonthlyCharges` (0,0041), `PaymentMethod` (0,0038), `TechSupport` (0,0028) | 0,003 – 0,007 | Refinam o ranking entre clientes de risco intermediário |
| **Sinal leve** | `StreamingMovies` (0,0022), `PaperlessBilling` (0,0020), `MultipleLines` (0,0016), `StreamingTV` (0,0014) | 0,001 – 0,002 | Contribuição pequena, mas positiva |
| **Impacto próximo de zero** | `gender` (0,0004), `OnlineBackup` (0,0004), `DeviceProtection` (0,0003), `SeniorCitizen` (0,0002), `Dependents` (0,0001), `PhoneService` (0,0001), `Partner` (-0,0001) | ≤ 0,0004 | Candidatas a experimento de simplificação futura (reduzir campos exigidos na API) |

### Hipóteses para evoluções futuras

- Testar no MLflow uma versão enxuta da API removendo as 6–7 colunas de menor *Permutation Importance* (especialmente `gender`, reduzindo também risco de viés demográfico) e comparar `cv_roc_auc` e `cv_pr_auc` contra o modelo atual.
- Testar *feature engineering* de domínio: razão `TotalCharges / max(tenure, 1)` vs. `MonthlyCharges` (variação histórica de mensalidade) e contagem total de serviços adicionais ativos por cliente.
