# Formas de encoding

Modelos só calculam com números. Encoding é a troca de uma coluna de texto (categoria) por números. A forma certa depende de três perguntas:

1. **A categoria tem ordem?** (ex.: mensal < 1 ano < 2 anos)
2. **Quantas categorias existem?** (poucas, como 2 a 10, ou muitas, como centenas de cidades)
3. **Qual modelo vai usar?** (linear, árvore ou rede neural)

As formas estão agrupadas pelo princípio que usam. Cada uma tem um exemplo de código e o **dado final**, isto é, como a tabela fica depois do encoding.

## Mapa dos grupos

```mermaid
flowchart LR
    E[Encoding de categorias] --> G1[Grupo 1: Indicadores 0/1]
    E --> G2[Grupo 2: Ordem e índice]
    E --> G3[Grupo 3: Compactação]
    E --> G4[Grupo 4: Estatística da coluna]
    E --> G5[Grupo 5: Supervisionados pelo alvo]
    E --> G6[Grupo 6: Estrutura especial]
    G1 --> A1[Binário 0/1<br/>One-hot<br/>Dummy<br/>Agrupar raras]
    G2 --> A2[Ordinal<br/>Label]
    G3 --> A3[Binary encoding<br/>Hashing]
    G4 --> A4[Contagem<br/>Frequência]
    G5 --> A5[Target encoding<br/>Leave-one-out<br/>CatBoost<br/>WoE]
    G6 --> A6[Cíclico<br/>Embeddings]
```

## Dados de exemplo

Todos os exemplos usam esta tabela pequena, com colunas da base Telco Customer Churn:

```python
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "Partner": ["Yes", "No", "No", "Yes", "No", "Yes", "No", "No"],
    "Contract": ["Month-to-month", "One year", "Month-to-month", "Two year",
                 "Month-to-month", "One year", "Two year", "Month-to-month"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Electronic check",
                      "Bank transfer (automatic)", "Electronic check",
                      "Credit card (automatic)", "Mailed check", "Electronic check"],
    "Churn": [1, 0, 1, 0, 1, 0, 0, 0],
})
print(df)
```

**Tabela original:**

```text
  Partner        Contract              PaymentMethod  Churn
0     Yes  Month-to-month           Electronic check      1
1      No        One year               Mailed check      0
2      No  Month-to-month           Electronic check      1
3     Yes        Two year  Bank transfer (automatic)      0
4      No  Month-to-month           Electronic check      1
5     Yes        One year    Credit card (automatic)      0
6      No        Two year               Mailed check      0
7      No  Month-to-month           Electronic check      0
```


---

## 1. Indicadores 0/1

Cada categoria vira uma coluna que diz "é" (1) ou "não é" (0). Não cria ordem nem tamanho entre as categorias.

```mermaid
flowchart LR
    A["PaymentMethod<br/>Electronic check"] --> B["PM_Bank = 0<br/>PM_Credit = 0<br/>PM_Electronic = 1<br/>PM_Mailed = 0"]
```

**Limite:** com muitas categorias, o one-hot cria colunas demais.

### Binário 0/1

Coluna com só duas respostas vira 0 e 1. Use em `Yes`/`No`, `Male`/`Female` e no alvo `Churn`.

```python
binario = df[["Partner"]].copy()
binario["Partner_bin"] = binario["Partner"].map({"No": 0, "Yes": 1})
print(binario)
```

**Dado final:**

```text
  Partner  Partner_bin
0     Yes            1
1      No            0
2      No            0
3     Yes            1
4      No            0
5     Yes            1
6      No            0
7      No            0
```


### One-hot

Uma coluna 0/1 para cada categoria. Use em categorias sem ordem e com poucos valores; funciona em qualquer modelo.

```python
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False)
valores = ohe.fit_transform(df[["PaymentMethod"]])
one_hot = pd.DataFrame(valores, columns=ohe.get_feature_names_out()).astype(int)
print(one_hot)
```

**Dado final:**

```text
   PaymentMethod_Bank transfer (automatic)  PaymentMethod_Credit card (automatic)  PaymentMethod_Electronic check  PaymentMethod_Mailed check
0                                        0                                      0                               1                           0
1                                        0                                      0                               0                           1
2                                        0                                      0                               1                           0
3                                        1                                      0                               0                           0
4                                        0                                      0                               1                           0
5                                        0                                      1                               0                           0
6                                        0                                      0                               0                           1
7                                        0                                      0                               1                           0
```


### Dummy (one-hot sem uma coluna)

Igual ao one-hot, mas tira uma categoria, que vira a referência (todas as colunas em 0). Use na regressão logística sem regularização: as colunas do one-hot completo sempre somam 1, o que deixa o modelo ambíguo.

```python
dummy = pd.get_dummies(df["PaymentMethod"], prefix="PM", drop_first=True, dtype=int)
print(dummy)
# A categoria removida ("Bank transfer") é a linha com todas as colunas em 0
```

**Dado final:**

```text
   PM_Credit card (automatic)  PM_Electronic check  PM_Mailed check
0                           0                    1                0
1                           0                    0                1
2                           0                    1                0
3                           0                    0                0
4                           0                    1                0
5                           1                    0                0
6                           0                    0                1
7                           0                    1                0
```


### Agrupar categorias raras

Junta as categorias pouco frequentes em uma coluna "infrequent" antes do one-hot. Use quando algumas categorias aparecem poucas vezes e virariam colunas quase vazias.

```python
ohe_raras = OneHotEncoder(min_frequency=2, sparse_output=False)
valores = ohe_raras.fit_transform(df[["PaymentMethod"]])
agrupado = pd.DataFrame(valores, columns=ohe_raras.get_feature_names_out()).astype(int)
print(agrupado)
# "Bank transfer" e "Credit card" aparecem 1 vez cada e foram juntadas
```

**Dado final:**

```text
   PaymentMethod_Electronic check  PaymentMethod_Mailed check  PaymentMethod_infrequent_sklearn
0                               1                           0                                 0
1                               0                           1                                 0
2                               1                           0                                 0
3                               0                           0                                 1
4                               1                           0                                 0
5                               0                           0                                 1
6                               0                           1                                 0
7                               1                           0                                 0
```


---

## 2. Ordem e índice

Cada categoria vira um único número inteiro.

```mermaid
flowchart LR
    M[Month-to-month] --> M0[0]
    O[One year] --> O1[1]
    T[Two year] --> T2[2]
```

**Cuidado:** em modelos lineares e redes neurais, o label encoding cria uma ordem falsa. O modelo passa a achar que a categoria 3 "vale mais" que a 1.

### Ordinal

Números que seguem uma ordem real. Use quando a ordem existe e o passo entre os níveis faz sentido.

```python
from sklearn.preprocessing import OrdinalEncoder

ordem = [["Month-to-month", "One year", "Two year"]]
ord_enc = OrdinalEncoder(categories=ordem)
ordinal = df[["Contract"]].copy()
ordinal["Contract_ord"] = ord_enc.fit_transform(df[["Contract"]]).astype(int)
print(ordinal)
```

**Dado final:**

```text
         Contract  Contract_ord
0  Month-to-month             0
1        One year             1
2  Month-to-month             0
3        Two year             2
4  Month-to-month             0
5        One year             1
6        Two year             2
7  Month-to-month             0
```


### Label

Números arbitrários, em ordem alfabética, sem significado. Use em árvores e florestas, que só cortam a coluna em grupos.

```python
label = df[["PaymentMethod"]].copy()
label["PM_label"] = label["PaymentMethod"].astype("category").cat.codes
print(label)
```

**Dado final:**

```text
               PaymentMethod  PM_label
0           Electronic check         2
1               Mailed check         3
2           Electronic check         2
3  Bank transfer (automatic)         0
4           Electronic check         2
5    Credit card (automatic)         1
6               Mailed check         3
7           Electronic check         2
```


---

## 3. Compactação para muitas categorias

Representam muitas categorias em poucas colunas, sem olhar para o alvo.

```mermaid
flowchart LR
    A["100 categorias"] -->|one-hot| B["100 colunas"]
    A -->|binary| C["7 colunas<br/>(2^7 = 128)"]
    A -->|hashing| D["n colunas fixas<br/>(você escolhe)"]
```

**Troca:** economiza colunas, mas as colunas perdem significado e ficam difíceis de interpretar.

### Binary encoding

Numera as categorias e escreve o número em binário. 4 categorias cabem em 2 colunas; 100 categorias, em 7.

```python
codigos = (df["PaymentMethod"].astype("category").cat.codes + 1).astype(int)   # 1 a 4
n_bits = int(np.ceil(np.log2(codigos.max() + 1)))                 # 3 bits para o número 4
binary = df[["PaymentMethod"]].copy()
for bit in range(n_bits):
    binary[f"PM_bit{bit}"] = (codigos // 2 ** (n_bits - 1 - bit)) % 2
print(binary)
# Na prática: category_encoders.BinaryEncoder
```

**Dado final:**

```text
               PaymentMethod  PM_bit0  PM_bit1  PM_bit2
0           Electronic check        0        1        1
1               Mailed check        1        0        0
2           Electronic check        0        1        1
3  Bank transfer (automatic)        0        0        1
4           Electronic check        0        1        1
5    Credit card (automatic)        0        1        0
6               Mailed check        1        0        0
7           Electronic check        0        1        1
```


### Hashing

Uma função hash joga cada categoria em um número fixo de colunas. Categorias diferentes podem cair na mesma coluna (colisão). Use com muitas categorias ou quando surgem categorias novas em produção (IDs, URLs, termos de busca).

```python
from sklearn.feature_extraction import FeatureHasher

hasher = FeatureHasher(n_features=4, input_type="string")
valores = hasher.transform(df[["PaymentMethod"]].values.tolist()).toarray().astype(int)
hashing = pd.DataFrame(valores, columns=[f"hash_{i}" for i in range(4)])
hashing.insert(0, "PaymentMethod", df["PaymentMethod"])
print(hashing)
# Colisão: "Mailed check" e "Credit card" caíram na mesma coluna (hash_0)
# O sinal (+1 ou -1) também vem do hash e ajuda a compensar colisões
```

**Dado final:**

```text
               PaymentMethod  hash_0  hash_1  hash_2  hash_3
0           Electronic check       0       0       0       1
1               Mailed check       1       0       0       0
2           Electronic check       0       0       0       1
3  Bank transfer (automatic)       0      -1       0       0
4           Electronic check       0       0       0       1
5    Credit card (automatic)       1       0       0       0
6               Mailed check       1       0       0       0
7           Electronic check       0       0       0       1
```


---

## 4. Estatística da própria coluna (sem o alvo)

A categoria vira um número calculado a partir dos próprios dados. Use com muitas categorias, quando a raridade ou a popularidade já é informação.

**Cuidado:** duas categorias com a mesma contagem viram o mesmo número. A contagem deve ser calculada só no treino.

### Contagem e frequência

```python
contagem = df["PaymentMethod"].value_counts()
freq = df["PaymentMethod"].value_counts(normalize=True)

estat = df[["PaymentMethod"]].copy()
estat["PM_contagem"] = estat["PaymentMethod"].map(contagem)
estat["PM_frequencia"] = estat["PaymentMethod"].map(freq).round(3)
print(estat)
# "Bank transfer" e "Credit card" ficaram iguais: os dois aparecem 1 vez
```

**Dado final:**

```text
               PaymentMethod  PM_contagem  PM_frequencia
0           Electronic check            4          0.500
1               Mailed check            2          0.250
2           Electronic check            4          0.500
3  Bank transfer (automatic)            1          0.125
4           Electronic check            4          0.500
5    Credit card (automatic)            1          0.125
6               Mailed check            2          0.250
7           Electronic check            4          0.500
```


---

## 5. Supervisionados pelo alvo

A categoria vira um número que resume a relação dela com o alvo (por exemplo, a taxa de churn). São os mais poderosos e os mais arriscados: o risco é vazar o alvo para o treino e gerar overfitting.

**Regra obrigatória:** o cálculo usa só o treino e, na validação cruzada, é refeito dentro de cada fold.

```mermaid
flowchart TB
    subgraph Errado["Errado: vazamento"]
        A1[Base inteira] --> A2[Calcula a taxa de churn por categoria] --> A3[Split] --> A4[Nota otimista no teste]
    end
    subgraph Certo["Certo"]
        B1[Base inteira] --> B2[Split]
        B2 --> B3[Treino: calcula a taxa de churn por categoria]
        B3 --> B4[Aplica a mesma tabela no teste]
        B2 --> B4
    end
```

### Target encoding (média do alvo)

Troca a categoria pela taxa de churn dela. Com suavização, categorias pequenas puxam para a média geral. Use com muitas categorias, como cidade ou produto.

```python
media_geral = df["Churn"].mean()
grupo = df.groupby("PaymentMethod")["Churn"].agg(["mean", "count"])

m = 2  # força da suavização: quanto maior, mais puxa para a média geral
suavizado = (grupo["count"] * grupo["mean"] + m * media_geral) / (grupo["count"] + m)

target = df[["PaymentMethod", "Churn"]].copy()
target["PM_target"] = target["PaymentMethod"].map(grupo["mean"]).round(3)
target["PM_target_suav"] = target["PaymentMethod"].map(suavizado).round(3)
print(target)
# Na prática: sklearn.preprocessing.TargetEncoder, que já faz a validação cruzada interna
```

**Dado final:**

```text
               PaymentMethod  Churn  PM_target  PM_target_suav
0           Electronic check      1       0.75           0.625
1               Mailed check      0       0.00           0.188
2           Electronic check      1       0.75           0.625
3  Bank transfer (automatic)      0       0.00           0.250
4           Electronic check      1       0.75           0.625
5    Credit card (automatic)      0       0.00           0.250
6               Mailed check      0       0.00           0.188
7           Electronic check      0       0.75           0.625
```


### Leave-one-out

Igual ao target encoding, mas a média de cada linha ignora a própria linha. Assim, o valor de uma linha não carrega a resposta dela mesma.

```python
soma = df.groupby("PaymentMethod")["Churn"].transform("sum")
qtd = df.groupby("PaymentMethod")["Churn"].transform("count")

loo = df[["PaymentMethod", "Churn"]].copy()
loo["PM_loo"] = ((soma - df["Churn"]) / (qtd - 1)).round(3)
print(loo)
# Categoria com 1 linha fica sem dado (NaN): ali se usa a média geral
```

**Dado final:**

```text
               PaymentMethod  Churn  PM_loo
0           Electronic check      1   0.667
1               Mailed check      0   0.000
2           Electronic check      1   0.667
3  Bank transfer (automatic)      0     NaN
4           Electronic check      1   0.667
5    Credit card (automatic)      0     NaN
6               Mailed check      0   0.000
7           Electronic check      0   1.000
```


### CatBoost encoding

A média de cada linha usa só as linhas que vieram antes dela, numa ordem embaralhada, com a média geral como ponto de partida. O CatBoost já faz isso sozinho.

```python
ordem = df.sample(frac=1, random_state=42)
anteriores_soma = ordem.groupby("PaymentMethod")["Churn"].cumsum() - ordem["Churn"]
anteriores_qtd = ordem.groupby("PaymentMethod").cumcount()

a = 1  # peso da média geral
catboost = ordem[["PaymentMethod", "Churn"]].copy()
catboost["PM_catboost"] = ((anteriores_soma + a * media_geral) / (anteriores_qtd + a)).round(3)
print(catboost.sort_index())
# A primeira linha de cada categoria só conhece a média geral (0.375)
```

**Dado final:**

```text
               PaymentMethod  Churn  PM_catboost
0           Electronic check      1        0.375
1               Mailed check      0        0.375
2           Electronic check      1        0.458
3  Bank transfer (automatic)      0        0.375
4           Electronic check      1        0.594
5    Credit card (automatic)      0        0.375
6               Mailed check      0        0.188
7           Electronic check      0        0.688
```


### WoE (Weight of Evidence)

Troca a categoria por `ln(% dos que ficam / % dos que cancelam)` naquela categoria. Valor negativo indica mais churn que a média. Clássico de crédito e churn com regressão logística, porque deixa a relação com o alvo linear e fácil de explicar.

```python
tab = pd.crosstab(df["PaymentMethod"], df["Churn"]) + 0.5   # +0.5 evita divisão por zero
pct_ficam = tab[0] / tab[0].sum()
pct_cancelam = tab[1] / tab[1].sum()
woe = np.log(pct_ficam / pct_cancelam)

woe_df = df[["PaymentMethod", "Churn"]].copy()
woe_df["PM_woe"] = woe_df["PaymentMethod"].map(woe).round(3)
print(woe_df)
```

**Dado final:**

```text
               PaymentMethod  Churn  PM_woe
0           Electronic check      1  -1.184
1               Mailed check      0   1.273
2           Electronic check      1  -1.184
3  Bank transfer (automatic)      0   0.762
4           Electronic check      1  -1.184
5    Credit card (automatic)      0   0.762
6               Mailed check      0   1.273
7           Electronic check      0  -1.184
```


---

## 6. Estrutura especial

Formas para tipos de dado com uma estrutura própria.

### Cíclico (seno e cosseno)

Mês, dia da semana ou hora viram duas colunas, `sin` e `cos`. Cada valor vira um ponto num círculo, e dezembro fica perto de janeiro.

```text
                 abr (sin = 1)
                    .
          jan .           . jul
    (cos = 1)                 (cos = -1)
                    .
                 out (sin = -1)

  Número puro:   dez = 12 e jan = 1 ficam longe (distância 11)
  Seno/cosseno:  dez e jan ficam vizinhos no círculo
```

```python
meses = pd.DataFrame({"mes": [1, 3, 6, 9, 12]})
meses["mes_sin"] = np.sin(2 * np.pi * (meses["mes"] - 1) / 12).round(3)
meses["mes_cos"] = np.cos(2 * np.pi * (meses["mes"] - 1) / 12).round(3)
print(meses)
```

**Dado final:**

```text
   mes  mes_sin  mes_cos
0    1    0.000    1.000
1    3    0.866    0.500
2    6    0.500   -0.866
3    9   -0.866   -0.500
4   12   -0.500    0.866
```


### Embeddings

Uma rede neural aprende um vetor denso para cada categoria. Categorias que se comportam parecido ficam com vetores próximos. Use em redes neurais com muitas categorias (usuário, produto, palavra).

```mermaid
flowchart LR
    A[PaymentMethod] --> B["índice<br/>(label)"] --> C["tabela de embedding<br/>4 categorias x 2 dimensões"] --> D["vetor [0.31, -0.12]"] --> E[restante da rede]
```

O exemplo abaixo mostra só o formato do dado final. Os números são aleatórios, como no início do treino; a rede ajusta esses valores durante o treinamento.

```python
categorias = df["PaymentMethod"].astype("category")
rng = np.random.default_rng(42)
tabela_embedding = rng.normal(0, 0.5, size=(len(categorias.cat.categories), 2))

vetores = tabela_embedding[categorias.cat.codes]
emb = pd.DataFrame(vetores.round(3), columns=["emb_0", "emb_1"])
emb.insert(0, "PaymentMethod", df["PaymentMethod"])
print(emb)
# Na prática: torch.nn.Embedding ou keras.layers.Embedding
```

**Dado final:**

```text
               PaymentMethod  emb_0  emb_1
0           Electronic check -0.976 -0.651
1               Mailed check  0.064 -0.158
2           Electronic check -0.976 -0.651
3  Bank transfer (automatic)  0.152 -0.520
4           Electronic check -0.976 -0.651
5    Credit card (automatic)  0.375  0.470
6               Mailed check  0.064 -0.158
7           Electronic check -0.976 -0.651
```


---

## Guia de escolha

```mermaid
flowchart TD
    S[Coluna de texto] --> Q1{Só duas respostas?}
    Q1 -->|sim| R1[Binário 0/1]
    Q1 -->|não| Q2{Tem ordem real?}
    Q2 -->|sim| R2[Ordinal]
    Q2 -->|não| Q3{Tempo que dá a volta?<br/>mês, hora}
    Q3 -->|sim| R3[Cíclico]
    Q3 -->|não| Q4{Poucas categorias?}
    Q4 -->|sim| R4[One-hot<br/>dummy na regressão logística]
    Q4 -->|não| Q5{Qual modelo?}
    Q5 -->|árvore| R5[Label, contagem<br/>ou target encoding]
    Q5 -->|linear| R6[Target encoding,<br/>WoE ou binary]
    Q5 -->|rede neural| R7[Embeddings]
    Q4 -.->|categorias novas<br/>em produção| R8[Hashing]
```

| Situação | Forma indicada |
| --- | --- |
| Só duas respostas | Binário 0/1 |
| Poucas categorias, sem ordem | One-hot (dummy na regressão logística sem regularização) |
| Categorias com ordem real | Ordinal |
| Muitas categorias, modelo de árvore | Label, contagem ou target encoding |
| Muitas categorias, modelo linear | Target encoding, WoE ou binary encoding |
| Categorias novas aparecendo em produção | Hashing |
| Tempo que dá a volta (mês, hora) | Cíclico |
| Rede neural com muitas categorias | Embeddings |

---

## Neste projeto (Telco Customer Churn)

As colunas de texto têm de 2 a 4 categorias, então o grupo 1 resolve.

- **Usado:** one-hot, com `drop="if_binary"`, para as colunas de texto, e binário 0/1 para o alvo `Churn`.
- **Alternativa possível:** `Contract` como ordinal (mensal < 1 ano < 2 anos).
- **Vale testar:** WoE na regressão logística, se a explicação dos coeficientes for importante.
- **Não se aplica:** os grupos 3, 5 e 6 resolvem colunas com muitas categorias ou dados de tempo, que esta base não tem. `customerID` é único por cliente e foi removido, não codificado.
