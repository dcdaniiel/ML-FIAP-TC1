# Model Card - Churn Telecom

Documentação do modelo campeão conforme estrutura proposta por Mitchell et al. (2019).

## Detalhes do modelo
- **Tipo / algoritmo:** `RandomForestClassifier` (Scikit-Learn) encapsulado em `Pipeline` com `ColumnTransformer` (`OneHotEncoder(drop="if_binary", handle_unknown="ignore")` para categóricas e `passthrough` para numéricas).
- **Hiperparâmetros principais:** `n_estimators=300`, `max_depth=8`, `min_samples_leaf=5`, `random_state=42`.
- **Corte de decisão operacional:** `threshold = 0.35` (otimizado por F1 apenas nas probabilidades *out-of-fold* da validação cruzada do treino, sem contato com o teste).
- **Versão:** `0.1.0` (`models/model.joblib` e `models/metadata.json`).
- **Data de treino:** 2026-11-30 (UTC).
- **Responsáveis:** Daniel Teixeira — Pós Tech FIAP em Machine Learning Engineering (Tech Challenge Fase 1).

## Uso pretendido
- **Caso de uso principal:** Estimar a probabilidade individual de cancelamento (churn) de clientes ativos de telecomunicações para priorização de campanhas proativas de retenção (descontos, migração de plano anual, oferta de suporte/segurança).
- **Usuários previstos:** Times de CRM, Retenção, Diretoria Comercial e sistemas internos integrados à API REST (`POST /predict`).
- **Fora de escopo:** Decisões automáticas punitivas (como recusa de crédito, bloqueio de serviço ou discriminação de preço por atributo sensível), previsão de churn em outros setores fora de telecom sem retreinamento, ou uso como substituto de análise causal de retenção.

## Dados
- **Fonte do dataset:** Telco Customer Churn (IBM / Kaggle), versionado em `data/raw/Telco-Customer-Churn.csv`.
- **Volume (linhas / colunas):** 7.043 clientes e 21 colunas originais (19 features de entrada após remoção de `customerID`, mais o alvo binário `Churn` com taxa global de **26,54%**).
- **Divisão treino / validação / teste:** Split estratificado **80/20** (`seed = 42`) resultando em **5.634 clientes** de treino e **1.409 clientes** de teste. A seleção de modelo e o ajuste do corte usaram **validação cruzada estratificada de 5 folds** dentro do treino.
- **Pré-processamento aplicado:**
  - `TotalCharges` convertido para numérico; os 11 registros vazios correspondem a clientes com `tenure = 0` e recebem `0.0` (regra determinística, sem vazamento de dados).
  - Remoção de `customerID` e mapeamento de `Churn` (`No -> 0`, `Yes -> 1`).
  - `ColumnTransformer` dentro do `Pipeline`: `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` para as 15 categóricas; `StandardScaler` aplicado apenas a modelos sensíveis à escala (Regressão Logística e MLP) e `passthrough` para árvores.

## Métricas

### Comparação na validação cruzada (5 folds no treino — critério de seleção)

| Modelo | ROC-AUC (CV) | PR-AUC (CV) | F1 (CV) | Precision (CV) | Recall (CV) | Acurácia (CV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (campeão)** | **0,848** | **0,663** | 0,576 | 0,675 | 0,504 | 0,804 |
| Regressão Logística (baseline) | 0,846 | 0,662 | 0,593 | 0,653 | 0,544 | 0,802 |
| Regressão Logística Balanceada | 0,846 | 0,660 | 0,628 | 0,517 | 0,801 | 0,749 |
| MLPClassifier | 0,845 | 0,653 | 0,591 | 0,661 | 0,536 | 0,804 |
| Dummy (piso — classe majoritária) | 0,500 | 0,265 | 0,000 | 0,000 | 0,000 | 0,735 |

### Prova final no conjunto de teste (1.409 clientes, medida após seleção)

| Modelo | Corte | ROC-AUC | PR-AUC | F1 | Precision | Recall | Acurácia | Overfitting (Δ Acc) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (campeão)** | **0,35** | **0,842** | **0,655** | **0,621** | 0,551 | **0,711** | 0,769 | — |
| Random Forest (campeão) | 0,50 | 0,842 | 0,655 | 0,586 | 0,674 | 0,519 | 0,806 | 0,024 |
| Regressão Logística (baseline) | 0,50 | 0,842 | 0,634 | 0,606 | 0,658 | 0,561 | 0,806 | 0,000 |
| Regressão Logística Balanceada | 0,50 | 0,842 | 0,633 | 0,614 | 0,505 | 0,783 | 0,739 | 0,014 |
| MLPClassifier | 0,50 | 0,842 | 0,635 | 0,564 | 0,665 | 0,489 | 0,799 | 0,013 |
| Dummy (piso) | 0,50 | 0,500 | 0,265 | 0,000 | 0,000 | 0,000 | 0,735 | 0,000 |

**Justificativa da escolha:** O `RandomForestClassifier` alcançou o maior `ROC-AUC` (0,848) e `PR-AUC` (0,663) na validação cruzada, manteve o melhor `PR-AUC` no teste (0,655 vs. 0,634 do baseline) com baixo overfitting (0,024) e, com o corte de `0,35` calibrado na validação, elevou o recall de **51,9% para 71,1%** (+19,2 p.p.), reduzindo falsos negativos críticos para campanhas de retenção.

## Limitações
- **Base estática e sem dimensão temporal:** o dataset é um *snapshot* único sem datas de contrato ou histórico mensal de consumo, faturas em atraso ou chamados de suporte (variáveis fortes em telecom real).
- **Calibração probabilística:** florestas aleatórias tendem a comprimir probabilidades próximas dos extremos; caso a probabilidade passe a precificar ofertas diretamente, recomenda-se calibrar com `CalibratedClassifierCV`.
- **Desempenho em categorias inéditas:** o `OneHotEncoder(handle_unknown="ignore")` evita falhas em produção diante de novos meios de pagamento ou planos, mas atribui vetor zero até o próximo retreinamento.
- **Deriva de dados (*data drift*):** mudanças de precificação, novos planos ou concorrência exigem retreinamento periódico e acompanhamento contínuo das taxas de acerto em produção.

## Vieses e considerações éticas
- **Auditoria quantitativa com Fairlearn (`uv run churn-fairness`, relatório em `models/fairness_report.json`):**

| Atributo sensível | Subgrupos avaliados (teste, n = 1.409) | DP diff | DP ratio | Equalized Odds diff | Equal Opportunity diff (Recall) | Status |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **`gender`** | `Female` (687) vs. `Male` (722) | 0,0043 | 0,9877 | 0,0138 | **0,0029** | OK |
| **`SeniorCitizen`** | `Idoso` (222) vs. `Não idoso` (1.187) | 0,3096 | 0,4871 | 0,2382 | **0,1701** | ATENÇÃO |

- **Análise por gênero (`gender`):** equilíbrio elevado em todas as métricas (`Recall` de `71,0%` em mulheres vs. `71,3%` em homens; `DP ratio = 0,988`).
- **Análise por faixa etária (`SeniorCitizen`):** clientes idosos apresentam churn real de **44,1%** no teste (vs. **23,3%** em não idosos), o que eleva tanto o `Recall` (`83,7%` vs. `66,7%`) quanto o `FPR` (`41,9%` vs. `18,1%`).
- **Diretriz de governança:** o modelo é aprovado exclusivamente para **ações benéficas de retenção e suporte proativo**, sendo **vedado** seu uso em decisões punitivas ou restritivas (crédito, bloqueio ou precificação diferenciada). Detalhes de mitigação em [docs/governanca_e_fairness.md](governanca_e_fairness.md).
- **Privacidade e governança:** `customerID` é descartado no pré-processamento e nenhuma informação pessoal identificável (PII) é armazenada ou logada pela API de inferência.
