# Métricas de avaliação: modelo, problema de negócio e cenários

Uma métrica responde a uma pergunta: **"o modelo erra de um jeito que importa para o negócio?"**. Acurácia é só uma das respostas, e muitas vezes é a errada.

Este guia tem quatro partes:

1. **Explicação geral:** o que cada métrica mede, com exemplos calculados na base de churn.
2. **Métricas por tipo de problema:** classificação, regressão e ranking.
3. **Métricas por tipo de modelo:** o que muda entre chute, regressão logística, árvores e MLP.
4. **Cenários de negócio:** qual métrica usar em churn, fraude, crédito, saúde e outros casos.

> **Sobre os números:** todos os exemplos de churn vêm da base Telco Customer Churn, com o mesmo preparo do `eda.ipynb`. As métricas foram medidas com validação cruzada de 5 partes **dentro do treino** (5.634 clientes). O teste só aparece uma vez, no fim, como prova final.

---

## Parte 1. Explicação geral

### Métrica técnica e métrica de negócio

```mermaid
flowchart LR
    A[Problema de negócio<br/>reduzir cancelamentos] --> B[Erro que mais custa<br/>perder um cliente sem agir]
    B --> C[Métrica técnica<br/>recall, AUC, precision]
    C --> D[Métrica de negócio<br/>clientes retidos, lucro da campanha]
    D --> A
```

- **Métrica técnica:** mede o modelo (recall, AUC, RMSE). Serve para comparar modelos.
- **Métrica de negócio:** mede o resultado (receita salva, fraude evitada, custo). É o que o gestor vai cobrar.

Um bom projeto liga as duas: escolhe a métrica técnica que mais acompanha a métrica de negócio.

### A matriz de confusão

Quase todas as métricas de classificação saem desta tabela. "Positivo" é a classe que interessa: aqui, o cliente que **cancela**.

|  | Previsto: cancela | Previsto: fica |
| --- | --- | --- |
| **Real: cancela** | **VP** (verdadeiro positivo): acertou quem ia sair | **FN** (falso negativo): deixou escapar quem ia sair |
| **Real: fica** | **FP** (falso positivo): alarme falso | **VN** (verdadeiro negativo): acertou quem fica |

**Nesta base**, regressão logística com corte em 0,5 (validação cruzada no treino):

|  | Previsto: cancela | Previsto: fica |
| --- | --- | --- |
| **Real: cancela (1.495)** | VP = 813 | FN = 682 |
| **Real: fica (4.139)** | FP = 433 | VN = 3.706 |

```python
from sklearn.metrics import confusion_matrix

vn, fp, fn, vp = confusion_matrix(y_true, y_pred).ravel()
```

### As métricas, uma a uma

| Métrica | Fórmula | Pergunta que responde | Regressão logística (corte 0,5) |
| --- | --- | --- | --- |
| **Acurácia** | (VP + VN) / total | Quantos acertos no geral? | 0,802 |
| **Acurácia balanceada** | média de recall e especificidade | Quanto acerta em cada classe, com peso igual? | 0,720 |
| **Precision** | VP / (VP + FP) | Dos que o modelo apontou, quantos cancelam de verdade? | 0,652 |
| **Recall (sensibilidade)** | VP / (VP + FN) | Dos que cancelam, quantos o modelo encontrou? | 0,544 |
| **Especificidade** | VN / (VN + FP) | Dos que ficam, quantos o modelo deixou em paz? | 0,895 |
| **F1** | 2 × P × R / (P + R) | Equilíbrio entre precision e recall | 0,593 |
| **F2** | F-beta com beta = 2 | Equilíbrio com recall valendo mais | 0,563 |
| **ROC-AUC** | área sob a curva ROC | Chance de um cliente que cancela receber nota maior que um que fica | 0,846 |
| **PR-AUC (average precision)** | área sob a curva precision × recall | Qualidade em achar a classe rara, em todos os cortes | 0,658 |
| **Log loss** | penaliza probabilidade confiante e errada | As probabilidades fazem sentido? (menor é melhor) | 0,417 |
| **Brier score** | média de (probabilidade − real)² | Calibração das probabilidades (menor é melhor) | 0,135 |

```python
from sklearn import metrics

metrics.accuracy_score(y_true, y_pred)
metrics.balanced_accuracy_score(y_true, y_pred)
metrics.precision_score(y_true, y_pred)
metrics.recall_score(y_true, y_pred)
metrics.f1_score(y_true, y_pred)
metrics.fbeta_score(y_true, y_pred, beta=2)
metrics.roc_auc_score(y_true, y_proba)          # usa a probabilidade, não a classe
metrics.average_precision_score(y_true, y_proba)
metrics.log_loss(y_true, y_proba)
metrics.brier_score_loss(y_true, y_proba)
```

**Dois grupos de métricas:**

- **Dependem do corte** (acurácia, precision, recall, F1): precisam de uma decisão "cancela / não cancela", que nasce de um corte na probabilidade (por padrão, 0,5).
- **Não dependem do corte** (ROC-AUC, PR-AUC, log loss, Brier): olham para a probabilidade inteira. Servem para comparar modelos antes de escolher o corte.

### Por que a acurácia engana nesta base

Só 26,5% dos clientes cancelam. Compare três modelos:

| Modelo | Acurácia | Recall | Precision | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Chute "ninguém cancela" | **0,735** | 0,000 | 0,000 | 0,500 | 0,265 |
| Regressão logística | **0,802** | 0,544 | 0,652 | 0,846 | 0,658 |
| Regressão logística balanceada (`class_weight="balanced"`) | **0,749** | 0,801 | 0,517 | 0,845 | 0,657 |

- O chute tem acurácia de 73,5% e não encontra **nenhum** cliente que cancela.
- A versão balanceada tem acurácia **menor** que a normal, mas encontra 80% dos que cancelam, contra 54%. Para uma campanha de retenção, ela costuma ser mais útil.
- ROC-AUC e PR-AUC praticamente não mudaram entre as duas regressões: o "ranking" de risco é o mesmo. O que mudou foi onde fica o corte.

### O corte (threshold) é uma decisão de negócio

O modelo entrega uma probabilidade. O corte transforma essa probabilidade em ação.

```mermaid
flowchart LR
    A["Corte baixo (0,2)<br/>aciona muitos clientes"] --- B["Corte médio (0,4)"] --- C["Corte alto (0,6)<br/>aciona poucos clientes"]
    A -.-> A1[Recall alto<br/>muitos alarmes falsos]
    C -.-> C1[Precision alta<br/>muitos churns escapam]
```

Regressão logística, validação cruzada no treino:

| Corte | Clientes acionados | Recall | Precision | F1 | Acurácia |
| --- | --- | --- | --- | --- | --- |
| 0,2 | 2.691 | 0,855 | 0,475 | 0,611 | 0,711 |
| 0,3 | 2.117 | 0,767 | 0,541 | **0,635** | 0,766 |
| 0,4 | 1.672 | 0,664 | 0,594 | 0,627 | 0,790 |
| 0,5 | 1.246 | 0,544 | 0,652 | 0,593 | **0,802** |
| 0,6 | 834 | 0,396 | 0,710 | 0,508 | 0,797 |

O melhor corte para acurácia (0,5) não é o melhor para F1 (0,3), e nenhum dos dois é necessariamente o melhor para o negócio. Veja o cenário de churn na Parte 4.

**Regra:** o corte é escolhido na validação, nunca no teste.

### Métricas de ranking e de crédito

Quando a ação é "contatar os X% de maior risco", importa a qualidade do topo da lista:

| Métrica | O que mede | Nesta base (regressão logística) |
| --- | --- | --- |
| **Taxa no top k%** | % de churn entre os k% com maior probabilidade | top 10%: 75,3%; top 20%: 67,4% |
| **Lift** | taxa no top k% ÷ taxa média (26,5%) | top 10%: 2,84×; top 20%: 2,54× |
| **Captura** | % de todos os churns que estão no top k% | top 20% concentra 50,8% dos churns |
| **KS** | maior distância entre as curvas acumuladas das duas classes | 0,54 |
| **Gini** | 2 × AUC − 1 | 0,69 |

Lendo o lift: ligar para os 20% de clientes com maior risco encontra **2,5 vezes mais** cancelamentos do que ligar para 20% sorteados.

---

## Parte 2. Métricas por tipo de problema

```mermaid
flowchart TD
    P[Qual é a saída do modelo?] --> C{Categoria}
    P --> R{Número contínuo}
    P --> K{Lista ordenada}
    C -->|duas classes| C2[Classificação binária<br/>precision, recall, F1, ROC-AUC, PR-AUC]
    C -->|várias classes| C3[Multiclasse<br/>F1 macro, F1 weighted, matriz de confusão]
    R --> R1[Regressão<br/>MAE, RMSE, MAPE, R²]
    K --> K1[Ranking e recomendação<br/>precision@k, lift, NDCG]
```

### Classificação binária

Já coberta na Parte 1. Resumo da escolha:

| Situação | Métrica principal |
| --- | --- |
| Classes equilibradas, erros com custo parecido | Acurácia ou F1 |
| Classe rara e importante (churn, fraude, doença) | Recall, PR-AUC, F2 |
| Alarme falso caro (bloquear cliente bom, spam) | Precision |
| Comparar modelos sem escolher corte | ROC-AUC (ou PR-AUC se a classe for rara) |
| A probabilidade vira preço, limite ou provisão | Log loss, Brier, curva de calibração |

### Multiclasse

Exemplo: classificar o motivo do cancelamento em "preço", "suporte", "concorrência" e "mudança".

| Média | Como calcula | Quando usar |
| --- | --- | --- |
| **Macro** | Calcula a métrica por classe e tira a média simples | Todas as classes importam igual, inclusive as raras |
| **Weighted** | Média ponderada pelo tamanho de cada classe | Reflete a base, mas esconde classes pequenas ruins |
| **Micro** | Soma VP, FP e FN de todas as classes antes de calcular | Desempenho global; em multiclasse simples, é igual à acurácia |

```python
metrics.f1_score(y_true, y_pred, average="macro")
metrics.classification_report(y_true, y_pred)   # precision, recall e F1 por classe
```

### Regressão

Exemplo: prever quanto um cliente vai gastar no próximo ano (LTV) ou a demanda de chamados.

| Métrica | Fórmula | Leitura | Quando usar |
| --- | --- | --- | --- |
| **MAE** | média de \|real − previsto\| | Erro médio, na unidade do alvo (R$) | Erros grandes e pequenos pesam proporcionalmente |
| **RMSE** | raiz da média de (real − previsto)² | Pune mais os erros grandes | Errar muito em um caso é grave (estoque, energia) |
| **MAPE** | média de \|erro\| / real | Erro em % | Comparar séries de escalas diferentes; quebra com real perto de zero |
| **WAPE** | soma \|erro\| / soma real | Erro % ponderado pelo volume | Varejo e demanda, sem o problema do MAPE |
| **R²** | 1 − erro do modelo / erro de prever a média | Quanto da variação o modelo explica | Visão geral; não diz o tamanho do erro em R$ |

```python
metrics.mean_absolute_error(y_true, y_pred)
metrics.root_mean_squared_error(y_true, y_pred)
metrics.mean_absolute_percentage_error(y_true, y_pred)
metrics.r2_score(y_true, y_pred)
```

### Ranking e recomendação

| Métrica | O que mede | Quando usar |
| --- | --- | --- |
| **Precision@k** | % de acertos entre os k primeiros | Capacidade fixa (o time liga para 500 clientes por mês) |
| **Recall@k** | % de todos os relevantes que estão nos k primeiros | Quanto do problema o topo da lista cobre |
| **Lift@k** | taxa no top k ÷ taxa média | Mostrar ganho contra escolher ao acaso |
| **NDCG** | acerto ponderado pela posição na lista | Recomendação, busca: o 1º lugar vale mais que o 10º |

---

## Parte 3. Métricas por tipo de modelo

A métrica depende do problema, não do algoritmo. Mas cada modelo tem características que mudam **como** você mede:

| Modelo | O que entrega | Cuidados na avaliação |
| --- | --- | --- |
| **Chute (`DummyClassifier`)** | Sempre a classe mais comum, ou a proporção | É o **piso**. Todo modelo precisa vencê-lo nas métricas que importam |
| **Regressão logística** | Probabilidades em geral bem calibradas | Log loss e Brier fazem sentido direto. Classe rara: testar `class_weight="balanced"` ou mudar o corte |
| **Árvore de decisão** | Probabilidade em "degraus" (fração da folha) | Probabilidades pouco calibradas; árvore funda decora o treino. Comparar treino e validação |
| **Random Forest / Gradient Boosting** | Bom ranking (AUC alta) | Probabilidades tendem a ficar comprimidas perto do meio. Se a probabilidade for usada como valor, calibrar (`CalibratedClassifierCV`) |
| **MLP (rede neural)** | Probabilidades que podem ser confiantes demais | Acompanhar log loss de treino e validação por época; usar `early_stopping` |

**Regras que valem para todos:**

- Compare modelos pela mesma métrica, na mesma validação cruzada, com a mesma semente.
- Mostre sempre a nota do treino ao lado da de validação (diagnóstico de overfitting).
- Mostre sempre o chute ao lado (diagnóstico de underfitting).
- O teste entra uma vez, no fim, só para o modelo escolhido.

```python
from sklearn.model_selection import StratifiedKFold, cross_validate

resultado = cross_validate(
    modelo, X_train, y_train,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring=["roc_auc", "average_precision", "recall", "precision", "f1"],
    return_train_score=True,   # nota do treino ao lado da validação
)
```

---

## Parte 4. Cenários de negócio

A pergunta central de cada cenário é: **qual erro custa mais caro, o FN ou o FP?**

```mermaid
flowchart TD
    Q{Qual erro custa mais?} -->|deixar passar um positivo<br/>FN| R[Priorizar recall<br/>F2, PR-AUC]
    Q -->|alarme falso<br/>FP| P[Priorizar precision]
    Q -->|os dois, parecido| F[F1 ou acurácia balanceada]
    Q -->|a ação tem capacidade fixa| K[Precision@k, lift]
    Q -->|a probabilidade vira valor| C[Log loss, calibração]
```

### Cenário 1: churn de telecom (este projeto)

- **Ação:** oferecer um desconto de retenção para quem o modelo apontar.
- **FN (churn não detectado):** o cliente sai e leva a receita. Caro.
- **FP (alarme falso):** paga um desconto para quem ia ficar. Barato, comparado ao FN.
- **Métricas:** ROC-AUC e PR-AUC para comparar modelos; recall e precision no corte escolhido; lift no top 20%; lucro da campanha.

**Exemplo de métrica de negócio** (premissas hipotéticas, para ilustrar):

- A oferta custa **R$ 50** por cliente acionado.
- **30%** dos clientes que iam cancelar aceitam a oferta e ficam.
- Cada cliente salvo vale **12 mensalidades** (média de R$ 74,44 entre quem cancela).

```python
valor_cliente = 12 * monthly_charges
acionado = y_proba >= corte
lucro = (0.30 * valor_cliente * y_true * acionado).sum() - 50 * acionado.sum()
```

| Corte | Clientes acionados | Recall | Lucro estimado (treino, validação cruzada) |
| --- | --- | --- | --- |
| 0,1 | 3.517 | | R$ 205.821 |
| **0,2** | 2.691 | 0,855 | **R$ 219.226** |
| 0,3 | 2.117 | 0,767 | R$ 217.128 |
| 0,4 | 1.672 | 0,664 | R$ 201.513 |
| 0,5 | 1.246 | 0,544 | R$ 176.253 |
| 0,6 | 834 | 0,396 | R$ 134.327 |
| 0,7 | 402 | | R$ 76.084 |

O corte padrão de 0,5 (melhor acurácia) rende cerca de **R$ 43 mil a menos** que o corte de 0,2. Com essas premissas, vale aceitar muito alarme falso, porque o desconto é barato perto do cliente perdido. Se a oferta custasse R$ 300, o corte ideal subiria.

### Cenário 2: fraude em cartão

- **FN:** a fraude passa e o banco paga o prejuízo. Muito caro.
- **FP:** a compra legítima é bloqueada e o cliente fica irritado. Custo menor, mas real.
- **Particularidade:** a fraude é rara (às vezes menos de 0,5% das transações). A acurácia fica perto de 99,5% com qualquer modelo e não diz nada.
- **Métricas:** PR-AUC, recall com precision mínima aceitável, valor em R$ de fraude evitada.

### Cenário 3: concessão de crédito

- **FN (aprovar quem não paga):** perda do valor emprestado.
- **FP (negar quem pagaria):** perda da margem do empréstimo.
- **Particularidade:** a probabilidade vira preço (taxa de juros), limite e provisão. Precisa ser bem calibrada.
- **Métricas:** KS e Gini (padrão do mercado de crédito), AUC, inadimplência por faixa de score, calibração (Brier, curva de calibração).

### Cenário 4: triagem de doença

- **FN:** um doente vai para casa sem tratamento. Gravíssimo.
- **FP:** uma pessoa saudável faz um exame extra.
- **Métricas:** recall (sensibilidade) muito alto, com especificidade aceitável; F2 ou F3 em vez de F1.

### Cenário 5: filtro de spam

- **FN:** um spam chega à caixa de entrada. Incômodo.
- **FP:** um e-mail importante vai para o spam. Caro.
- **Métricas:** precision alta; recall vem em segundo lugar.

### Cenário 6: capacidade fixa de atendimento

- **Exemplo:** o time de retenção consegue ligar para 500 clientes por mês, nem mais nem menos.
- **Particularidade:** o corte é dado pela capacidade, não pela probabilidade.
- **Métricas:** precision@500, lift@500 e captura (quantos churns estão nessa lista).

### Cenário 7: previsão de demanda (regressão)

- **Sobra:** estoque parado e custo de armazenagem.
- **Falta:** venda perdida.
- **Métricas:** WAPE ou MAPE para o time de negócio; RMSE quando faltas grandes são muito piores; viés (o modelo erra mais para cima ou para baixo?).

### Cenário 8: preço de imóvel (regressão)

- **Erro:** avaliar o imóvel acima ou abaixo do valor real.
- **Métricas:** MAE em R$ (fácil de explicar) e MAPE (erro relativo entre imóveis baratos e caros).

### Resumo dos cenários

| Cenário | Erro mais caro | Métrica principal | Apoio |
| --- | --- | --- | --- |
| Churn | FN | Recall no corte de lucro, PR-AUC | Lift@k, lucro da campanha |
| Fraude | FN | PR-AUC, recall | Precision mínima, R$ evitado |
| Crédito | Os dois, com valores diferentes | KS, Gini | Calibração, inadimplência por faixa |
| Doença | FN | Recall (sensibilidade) | Especificidade, F2 |
| Spam | FP | Precision | Recall |
| Capacidade fixa | Lista ruim | Precision@k | Lift@k, captura |
| Demanda | Depende do custo de sobra e falta | WAPE | RMSE, viés |
| Preço de imóvel | Erro grande | MAE | MAPE |

---

## Neste projeto

| Papel | Métrica | Por quê |
| --- | --- | --- |
| **Comparar modelos** (Etapa 2) | ROC-AUC e PR-AUC na validação cruzada | Não dependem do corte; PR-AUC é sensível à classe rara |
| **Escolher o corte** | Lucro da campanha (ou F2) na validação | O erro FN é mais caro que o FP |
| **Reportar no Model Card** | Recall, precision, F1 e AUC no teste | Pedido do template, medido uma vez no fim |
| **Piso** | Chute "ninguém cancela" | Acurácia 73,5%, recall 0; todo modelo precisa superar nas métricas acima |
| **Diagnóstico** | Nota do treino ao lado da validação | Detectar overfitting |

**Resultado no teste** (regressão logística, corte 0,5, medida uma única vez): acurácia 0,806, precision 0,658, recall 0,561, F1 0,606, ROC-AUC 0,842, PR-AUC 0,634. Os números ficaram próximos da validação cruzada, sinal de que o modelo generaliza.
