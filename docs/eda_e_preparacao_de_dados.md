# EDA e preparação de dados: variações e decisões

Antes de escolher qualquer algoritmo, a qualidade do modelo depende de entender a base e preparar os dados sem introduzir vazamento (*data leakage*). Este guia organiza as variações mais usadas na Etapa 1 — da exploração inicial ao split e à escala — e explica qual opção foi aplicada neste projeto.

## Fluxo da preparação de dados

```mermaid
flowchart LR
    A[Base bruta<br/>CSV] --> B[EDA<br/>univariada e bivariada]
    B --> C[Limpeza determinística<br/>tipos, IDs, regras fixas]
    C --> D[Split treino / teste<br/>antes de aprender estatísticas]
    D --> E[Transformações no Pipeline<br/>imputação, escala, encoding]
    E --> F[Modelo]
```

**Regra de ouro:** qualquer transformação que dependa de estatísticas dos dados (média, mediana, desvio padrão, categorias observadas) deve ser ajustada **apenas no treino** — e refeita dentro de cada fold na validação cruzada.

---

## 1. Análise Exploratória de Dados (EDA)

Uma EDA completa responde a três perguntas em sequência:

| Camada | Pergunta que responde | Ferramentas típicas | O que revelou na Telco |
| --- | --- | --- | --- |
| **Estrutural** | Volume, tipos, duplicados, nulos aparentes e ocultos | `info()`, `describe()`, `duplicated()`, conversão de tipos | 7.043 linhas, 0 duplicados, `TotalCharges` chegou como texto com **11 espaços em branco** (`tenure = 0`) |
| **Univariada** | Qual o formato e espalhamento de cada variável e do alvo? | Histogramas, boxplots, `value_counts(normalize=True)` | Alvo desbalanceado (**26,54%** churn); `tenure` bimodal (novos vs. 72 meses); sem outliers além de 1,5×IQR |
| **Bivariada e correlação** | Quais características separam quem cancela de quem fica? | Taxa do alvo por categoria, boxplot por classe, matriz de correlação | Mediana de `tenure`: **10 meses** (churn) vs. **38 meses** (fica); contrato mensal (**42,7%**), fibra (**41,9%**) e `Electronic check` (**45,3%**) concentram churn; `tenure × TotalCharges` com `r = 0,83` |

---

## 2. Tratamento de valores ausentes (missing values)

A escolha certa depende do **porquê** o dado está ausente: erro de coleta, regra de negócio ou ausência informativa.

| Estratégia | Como funciona | Quando usar | Risco / cuidado |
| --- | --- | --- | --- |
| **Regra determinística de negócio** | Substitui por um valor fixo conhecido pelo domínio (ex.: `0.0`) | Quando o vazio tem significado exato (ex.: cliente novo sem fatura ainda) | Validar sempre se todos os vazios seguem a mesma regra |
| **Remoção de linhas (`dropna`)** | Descarta registros incompletos | Poucos casos (< 1%–2%) e ausência completamente aleatória | Perde dados e quebra na inferência se o vazio aparecer em produção |
| **Imputação simples (média, mediana, moda)** | Preenche com estatística da coluna (`SimpleImputer`) | Dados numéricos (mediana se assimétrico) ou categóricos (moda ou `"Desconhecido"`) | Reduz variância; precisa rodar dentro do `Pipeline` |
| **Imputação + flag de ausência** | Imputa e cria coluna binária `col_was_missing` | Quando o próprio fato de faltar dado carrega sinal preditivo | Aumenta dimensionalidade se muitas colunas tiverem vazios |
| **Imputação multivariada (KNN / Iterativa)** | Estima o valor faltante usando as demais colunas (`KNNImputer`) | Ausências relevantes com forte correlação entre features | Mais custosa e sensível à escala na inferência |

```python
import pandas as pd

# Exemplo determinístico aplicado na base Telco (sem estatística da base -> sem leakage)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
```

---

## 3. Tratamento de outliers

Um valor extremo pode ser **erro de medição** (corrigir/remover) ou **comportamento legítimo** (manter ou suavizar).

| Abordagem | Como funciona | Quando usar |
| --- | --- | --- |
| **Manter como está** | Nenhuma alteração nos extremos | Extremos reais de negócio e modelos baseados em árvores (pouco sensíveis) |
| **Regra de IQR (boxplot)** | Sinaliza valores fora de `[Q1 − 1,5×IQR, Q3 + 1,5×IQR]` | Inspeção exploratória rápida para distribuições assimétricas |
| **Winsorização / clipping** | Limita valores aos percentis (ex.: p1 e p99) | Modelos lineares ou redes neurais afetados por poucos valores extremos |
| **Transformação logarítmica (`log1p`)** | Comprime cauda longa à direita | Variáveis monetárias ou contagens com assimetria forte |

Na base Telco, os boxplots de `tenure`, `MonthlyCharges` e `TotalCharges` não apresentaram pontos fora dos limites de 1,5×IQR — portanto, não foi necessário cortar nem transformar extremos.

---

## 4. Escala e normalização de variáveis numéricas

Modelos baseados em distância ou gradiente (Regressão Logística, SVM, KNN, MLP) dependem da escala das features. Árvores de decisão apenas fazem cortes por ordem (`x <= corte`) e **não precisam de padronização**.

```mermaid
flowchart TD
    Q{O modelo usa gradiente<br/>ou distância?} -->|não: árvore / Random Forest| N[Passthrough<br/>mantém escala original]
    Q -->|sim: Linear / MLP / KNN| O{Há muitos outliers?}
    O -->|sim| R[RobustScaler<br/>mediana e IQR]
    O -->|não| B{Precisa ficar em 0..1?}
    B -->|sim| M[MinMaxScaler<br/>mínimo e máximo]
    B -->|não| S[StandardScaler<br/>média 0 e desvio 1]
```

| Técnica | Fórmula | Faixa resultante | Quando usar |
| --- | --- | --- | --- |
| **`StandardScaler`** | `(x − média) / desvio` | Sem limite fixo (média 0, desvio 1) | Padrão para Regressão Logística e `MLPClassifier` |
| **`MinMaxScaler`** | `(x − min) / (max − min)` | `[0, 1]` | Quando limites fixos são desejados (sensível a outliers) |
| **`RobustScaler`** | `(x − mediana) / IQR` | Centrada em 0 | Quando há outliers fortes que distorceriam média e desvio |
| **`passthrough`** | Mantém o valor original | Escala original | Árvores de decisão, Random Forest e Gradient Boosting |

---

## 5. Estratégias de divisão (Split)

A divisão entre treino e teste deve simular como o modelo será usado na prática.

| Tipo de split | Como funciona | Quando usar |
| --- | --- | --- |
| **Aleatório simples** | Sorteia linhas sem restrição | Regressão ou classificação com classes bem equilibradas e amostras independentes |
| **Estratificado (`stratify=y`)** | Mantém a mesma proporção das classes em treino e teste | Classificação desbalanceada (como churn a 26,5%) |
| **Temporal (cronológico)** | Passado no treino, futuro no teste | Séries temporais ou eventos com sazonalidade/deriva ao longo do tempo |
| **Por grupo (`GroupShuffleSplit`)** | Todas as linhas de um mesmo grupo ficam no mesmo lado | Múltiplos registros por cliente, paciente ou loja (evita memorizar o ID) |

---

## 6. Prevenção de vazamento de dados (Data Leakage)

*Data leakage* ocorre quando informação do teste (ou do futuro) influencia o treino, inflando artificialmente as métricas offline.

```mermaid
flowchart TB
    subgraph Errado["Errado: vazamento"]
        E1[Base inteira] --> E2[fit StandardScaler / OneHotEncoder] --> E3[Split treino/teste] --> E4[Métrica otimista]
    end
    subgraph Certo["Certo: Pipeline isolado"]
        C1[Base inteira] --> C2[Limpeza determinística] --> C3[Split estratificado]
        C3 --> C4[Pipeline ajusta pré-processador só no treino]
        C4 --> C5[Aplica no teste sem refit]
    end
```

Principais fontes de vazamento evitadas neste projeto:
- Ajustar `StandardScaler` ou `OneHotEncoder` antes do split (evitado colocando ambos dentro do `Pipeline`).
- Deixar identificadores únicos (`customerID`) como feature (removido em `clean()`).
- Usar métricas do conjunto de teste para escolher o modelo ou ajustar o corte de decisão (ambos feitos na validação cruzada do treino).

---

## Neste projeto (Telco Customer Churn)

| Decisão | Implementação | Onde está no código |
| --- | --- | --- |
| **Limpeza determinística** | `TotalCharges` numérico com vazios (`tenure = 0`) preenchidos com `0.0`; remoção de `customerID`; `Churn` mapeado para `0/1` quando presente | `src/churn/data.py` (`clean`) |
| **Split** | 80% treino (5.634) / 20% teste (1.409), estratificado por `Churn`, `seed = 42` | `src/churn/data.py` (`split`) |
| **Escala numérica** | `StandardScaler` para Regressão Logística e `MLPClassifier`; `passthrough` para `RandomForestClassifier` | `src/churn/features.py` e `src/churn/train.py` |
| **Encoding categórico** | `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` dentro do `ColumnTransformer` | `src/churn/features.py` (ver `docs/formas_de_encoding.md`) |
| **Exploração visual** | Histogramas, boxplots, distribuição do alvo, correlação e taxa de churn por categoria | `notebooks/eda.ipynb` |
