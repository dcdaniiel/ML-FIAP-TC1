# Governança de modelos e equidade (Fairness) com Fairlearn

Um modelo pode ter excelente `ROC-AUC` e `F1` no agregado e, ainda assim, errar de forma desigual entre grupos demográficos. **Governança de ML** garante que o modelo seja auditável, transparente, usado apenas dentro do escopo aprovado e monitorado quanto a vieses com **Fairlearn**.

## Ciclo de governança de modelos

```mermaid
flowchart LR
    G1[1. Definir uso permitido<br/>ML Canvas e Model Card] --> G2[2. Auditar subgrupos<br/>Fairlearn MetricFrame]
    G2 --> G3{Disparidade<br/>acima da tolerância?}
    G3 -->|não| G4[Aprovar com monitoramento<br/>de drift em produção]
    G3 -->|sim| G5[Analisar causa:<br/>base rate vs. viés do modelo]
    G5 --> G6[Mitigar ou restringir escopo<br/>ThresholdOptimizer / política de uso]
    G6 --> G4
```

---

## 1. Principais métricas do Fairlearn

A escolha da métrica de equidade depende diretamente do **tipo de decisão** apoiada pelo modelo:

| Métrica Fairlearn | O que mede | Referência ideal | Quando priorizar |
| --- | --- | --- | --- |
| **`selection_rate`** | % de previsões positivas em cada grupo | — | Entender quem é acionado pela campanha ou decisão |
| **`demographic_parity_difference`** | Maior diferença de `selection_rate` entre grupos | Próximo de `0,0` | Quando a taxa de seleção precisa ser igual independente da taxa real |
| **`demographic_parity_ratio`** *(regra dos 80%)* | Razão `min(selection_rate) / max(selection_rate)` | `>= 0,80` | Critério clássico de *disparate impact* em crédito/RH |
| **`equal_opportunity_difference`** | Diferença de **Recall (TPR)** entre grupos | `<= 0,10` | **Campanhas de retenção / saúde:** garante que todos os grupos que realmente precisam têm chance semelhante de serem identificados |
| **`equalized_odds_difference`** | Maior diferença considerando **TPR e FPR** simultaneamente | `<= 0,10` | Decisões onde tanto o falso negativo quanto o falso positivo causam impacto direto |

### Decisão benéfica vs. decisão punitiva

```mermaid
flowchart TD
    D{A ação tomada para<br/>predição = 1 é:} -->|Benéfica<br/>desconto, suporte prioritário| B["Priorizar Equal Opportunity (Recall)<br/>Diferença de base rate explica maior acionamento"]
    D -->|Punitiva / restritiva<br/>negar crédito, cobrar mais caro| P["Exigir Equalized Odds / FPR baixo<br/>e mitigar antes de ir para produção"]
```

---

## 2. Estratégias de mitigação no Fairlearn

Quando uma disparidade é inaceitável para o caso de uso, o Fairlearn oferece três pontos de intervenção no pipeline:

| Momento | Algoritmo Fairlearn | Como atua | Trade-off |
| --- | --- | --- | --- |
| **Pré-processamento** | `CorrelationRemover` | Remove correlação linear entre features e o atributo sensível antes do treino | Simples, mas remove apenas dependência linear |
| **Durante o treino (*In-processing*)** | `ExponentiatedGradient` / `GridSearch` | Otimiza acurácia sujeita a restrições formais (`DemographicParity`, `EqualizedOdds`) | Maior controle teórico, porém mais lento para treinar |
| **Pós-processamento** | `ThresholdOptimizer` | Ajusta cortes de decisão específicos por grupo sem retreinar o modelo base | Rápido e fácil de auditar; exige informar o atributo sensível na inferência |

```python
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate

frame = MetricFrame(
    metrics={"selection_rate": selection_rate, "recall_tpr": true_positive_rate},
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=X_test["gender"],
)
print(frame.by_group)
```

---

## 3. Auditoria neste projeto (Telco Customer Churn)

A auditoria é executada de forma reprodutível com `uv run churn-fairness` (`src/churn/fairness.py`) sobre o modelo campeão (`RandomForestClassifier`, corte `0,35`, 1.409 clientes do conjunto de teste) e versionada em `models/fairness_report.json`.

### Resultado por gênero (`gender`) — **Dentro da tolerância (`OK`)**

| Grupo | Amostras | Churn real | Selection rate | Recall (TPR) | FPR | Precision | Acurácia |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Female` | 687 | 0,2809 | 0,3450 | 0,7098 | 0,2024 | 0,5781 | 0,7729 |
| `Male` | 722 | 0,2507 | 0,3407 | 0,7127 | 0,2163 | 0,5244 | 0,7659 |

- **Demographic Parity diff:** `0,0043` | **DP ratio:** `0,9877` (muito acima de `0,80`)
- **Equalized Odds diff:** `0,0138` | **Equal Opportunity diff (Recall):** **`0,0029`** *(tolerância `<= 0,10`)*
- **Diagnóstico:** comportamento praticamente idêntico entre clientes homens e mulheres.

### Resultado por faixa etária (`SeniorCitizen`) — **Ponto de atenção (`ATENÇÃO`)**

| Grupo | Amostras | Churn real | Selection rate | Recall (TPR) | FPR | Precision | Acurácia |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Idoso (1)` | 222 | **0,4414** | 0,6036 | 0,8367 | 0,4194 | 0,6119 | 0,6937 |
| `Não idoso (0)` | 1.187 | **0,2325** | 0,2940 | 0,6667 | 0,1811 | 0,5272 | 0,7835 |

- **Demographic Parity diff:** `0,3096` | **DP ratio:** `0,4871`
- **Equalized Odds diff:** `0,2382` | **Equal Opportunity diff (Recall):** **`0,1701`** *(acima da tolerância `0,10`)*

### Interpretação e diretrizes de governança aprovadas

1. **Causa estrutural identificada:** clientes idosos têm taxa real de cancelamento quase **2× maior** (`44,1%` vs. `23,3%`), associada na EDA à maior concentração em planos de fibra óptica e contrato mensal — por isso o modelo aciona esse grupo com mais frequência.
2. **Restrição obrigatória de uso (Policy Gate):** como a intervenção aprovada é **benéfica** (oferta de retenção, revisão de plano ou suporte dedicado), o recall mais alto (`83,7%`) ajuda a reter um segmento vulnerável. Entretanto, o alto `FPR` em idosos (`41,9%` vs. `18,1%`) **proíbe formalmente** reutilizar este modelo para decisões restritivas ou punitivas (como recusa de crédito ou aumento de preço).
3. **Plano de mitigação futura:** caso a operação decida equalizar `Recall` e `FPR` entre faixas etárias, aplicar `ThresholdOptimizer(constraints="equalized_odds")` na validação cruzada e reauditar via `uv run churn-fairness` antes do deploy.
