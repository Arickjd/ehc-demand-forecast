# Guia Técnico e Passo a Passo — Etapa do Chronos-3 em `univariate_forecast.ipynb`

Este documento explica **como o modelo `amazon/chronos-3-base` funciona internamente** e detalha **passo a passo o código** implementado na seção `### Chronos test` (células 14 a 22) do notebook [`univariate_forecast.ipynb`](univariate_forecast.ipynb) para prever a demanda brasileira de etanol hidratado.

---

## 1. Visão Geral: o que é o Chronos-3?

O **Chronos-3** (`chronos-forecasting >= 3.0`, desenvolvido pela Amazon Science) é um **modelo de fundação (*foundation model*) pré-treinado para séries temporais**. Diferentemente de modelos como `Prophet`, `SARIMAX`, `DLinear` ou `TiDE` — que precisam aprender todos os seus pesos do zero usando apenas os ~170–200 meses do seu histórico de etanol — o Chronos-3 já chega pré-treinado em milhões de séries temporais reais e sintéticas e faz previsões ***zero-shot*** (sem treinar nenhuma época nos seus dados).

No `univariate_forecast.ipynb`, o Chronos-3 é avaliado em **três modos**:
1. **Zero-Shot Univariado:** recebe apenas o histórico da demanda de etanol.
2. **Com Covariáveis (`future_df`):** recebe o histórico do etanol junto com séries exógenas (`paridade` etanol/gasolina e `log_sugar`).
3. **Guiado por Texto (`ForecastTexts` + `Statement`):** permite direcionar a previsão com eventos/cenários estruturados (como mudanças tributárias ou choques de safra/açúcar) sem precisar retreinar o modelo.

---

## 2. Como o `amazon/chronos-3-base` Funciona por Dentro

Os parâmetros abaixo foram extraídos diretamente da configuração do checkpoint carregado (`amazon/chronos-3-base`):

| Componente | Configuração em `amazon/chronos-3-base` | Papel no modelo |
| :--- | :--- | :--- |
| **Arquitetura base** | Transformer *encoder-only* (`24` camadas, `d_model = 1024`, `16` cabeças de atenção, `d_ff = 4096`) | Extrai dependências temporais de curto e longo prazo com codificação posicional rotativa (**RoPE**, `rope_theta = 10000`). |
| **Janela de contexto** | `context_length = 32.768` passos | Lê todo o histórico mensal do etanol (≈170–200 meses) de uma só vez com folga. |
| **Normalização + `arcsinh`** | Normalização por instância + `use_arcsinh = True` | Coloca cada série na própria escala e aplica $\operatorname{arcsinh}(\cdot)$ para comprimir *outliers* (como quedas bruscas de pandemia) de forma suave e exatamente reversível. |
| **Patching de entrada** | `input_patch_size = 16`, `stride = 16` | Agrupa blocos consecutivos de 16 pontos em um único *token* de entrada, reduzindo o custo da atenção. |
| **Saída direta multi-patch** | `output_patch_size = 16`, `max_output_patches = 64` | Gera até $64 \times 16 = \mathbf{1.024}$ **passos futuros de uma só vez** (sem recursão passo a passo para horizontes de até 1.024 meses). |
| **Previsão probabilística** | **103 quantis** (`0.001` até `0.999`) | Em vez de prever apenas um número, estima a distribuição completa em cada passo futuro. No `predict_df`, a coluna `predictions` corresponde à **mediana (`0.5`)**, e `0.1`–`0.9` formam o intervalo de confiança de 80%. |
| **Atenção em grupo (*Group Attention*)** | `logn_ref_group = 16` | Permite que a série alvo e as covariáveis (`paridade`, `log_sugar`) troquem informação via atenção cruzada entre séries do mesmo `item_id`. |
| **Codificação de texto** | `Qwen/Qwen3-Embedding-0.6B` (`embed_dim = 1024`, `text_version = 1`) + *Position Rows* (`11` tipos) | Traduz frases estruturadas (`Statement`) em vetores densos e máscaras temporais `0/1` alinhadas aos passos do horizonte. |

### Fluxo interno do modelo

```mermaid
flowchart LR
    A["Histórico da série\n(context_df)"] --> B["Normalização por instância\n+ transformação arcsinh"]
    C["Covariáveis futuras\n(future_df: paridade, log_sugar)"] --> B
    D["Texto estruturado\n(ForecastTexts / Statement)"] --> E["Qwen3-Embedding-0.6B\n(embedding semântico)"]
    D --> F["Position Rows 0/1\n(marca exata dos episodes)"]
    B --> G["Patching (tamanho 16)"]
    E --> H["Transformer Chronos-3\n(24 camadas, atenção temporal + de grupo)"]
    F --> H
    G --> H
    H --> I["Saída direta multi-patch\n(103 quantis por passo)"]
    I --> J["Inverso arcsinh + desnormalização\n(predictions = P50, P10..P90 em m³)"]
```

### Como o condicionamento por texto realmente atua (sem "mágica")

No módulo `chronos.chronos3.text.encoding`, cada `Statement` passado dentro de `ForecastTexts` gera **dois sinais sincronizados** que entram no Transformer:
1. **O que acontece (semântica):** o texto em `Statement.sentence` (ex.: `"a lasting positive level shift, occurring at 12 steps..."`) é convertido em embeddings de dimensão `1024` pelo modelo local **`Qwen/Qwen3-Embedding-0.6B`**.
2. **Quando acontece (ancoragem temporal):** o intervalo `episodes=((inicio, fim),)` gera automaticamente uma **linha de posição (*position row*)** — uma covariável futura binária (`0` fora do episódio, `1` dentro do episódio) marcada com o identificador do tipo de evento (`level_shift`, `mean_trend`, `jump`, `waypoint`, etc.).

Por isso, o Chronos-3 consegue aplicar o deslocamento **exatamente nos meses especificados**, mantendo a sazonalidade aprendida do histórico.

> **Nota importante:** o modo com texto usa o vocabulário estruturado `text_version = 1` em **inglês** e exige que os números de passo na frase batam com `episodes`. Além disso, quando `text` é fornecido, o *cross-learning* entre itens diferentes é desativado (cada série é prevista com seu próprio texto).

---

## 3. Explicação Passo a Passo do Código no Notebook

A etapa do Chronos-3 em [`univariate_forecast.ipynb`](univariate_forecast.ipynb) está organizada em **4 blocos de código** (células 16, 17, 20 e 22).

---

### Passo 1 — Carregamento do Pipeline (`Célula 16`)

```python
import torch
from chronos import Chronos3Pipeline
from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

DEVICE = "cpu"
pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-base", device_map=DEVICE)
TEXT_VERSION = pipeline.model.text_config.text_version
print(f"Chronos-3 carregado em {DEVICE} | text_version={TEXT_VERSION} | context_length={pipeline.model_context_length}")
```

- **`Chronos3Pipeline.from_pretrained("amazon/chronos-3-base", device_map="cpu")`:** carrega os pesos do modelo (≈947 MB) do cache local do Hugging Face (ou baixa na primeira execução) na CPU.
- **`TEXT_VERSION`:** lê a versão do vocabulário de texto que esse checkpoint entende (`text_version = 1`). Ele é obrigatório ao montar objetos `ForecastTexts` manualmente.
- **`pipeline.model_context_length`:** retorna `32768` (comprimento máximo de contexto aceito).

---

### Passo 2 — Funções Auxiliares de Inspeção e Visualização (`Célula 17`)

#### a) `statements_table(forecast_texts, item_id)`
Converte os índices numéricos de `episodes` (ex.: `(15, 22)`) em **datas legíveis (`YYYY-MM`)** a partir do `cutoff` (última data do histórico):

```python
at = lambda s: (item.cutoff + (s + 1) * step).strftime("%Y-%m")
```

Repare no `(s + 1)`: no Chronos-3, o **passo `0`** é o **primeiro mês previsto** (ou seja, `cutoff + 1 mês`). Essa função serve como auditoria visual para garantir que você não errou o índice de nenhum mês ao escrever um `Statement`.

#### b) `plot_chronos_forecasts(context_df, forecasts, test_df=None, ...)`
Desenha em escala de **Milhões de m³/mês** (`/ 1e6`):
- **Azul:** últimos `history_length` meses do histórico (`context_df`);
- **Preto com marcadores (quando `test_df` é passado):** série real observada (*ground truth*);
- **Linha sólida colorida:** mediana prevista (`df_f["predictions"]`, quantil `0.5`);
- **Faixa sombreada + linhas tracejadas:** intervalo preditivo de 80% (`df_f["0.1"]` até `df_f["0.9"]`);
- **Linha vertical tracejada:** fronteira exata entre histórico e horizonte previsto (`cutoff`).

---

### Passo 3 — Validação Holdout de 36 Meses contra a Série Real (`Célula 20`)

#### a) Montagem do DataFrame no formato exigido pelo Chronos-3
O método `pipeline.predict_df` espera um DataFrame em formato *long* com 3 colunas obrigatórias (`item_id`, `timestamp`, `target`) mais quaisquer colunas extras de covariáveis:

```python
VAL_H = 36

df_eth_c3 = pd.DataFrame({
    "item_id": "etanol_hidratado",
    "timestamp": dem.index,
    "target": dem[COL_ETH].values.astype(float),
    "paridade": df_cov_dir.loc[dem.index, "paridade"].values,
    "log_sugar": df_cov_dir.loc[dem.index, "log_sugar"].values,
})
```

Em seguida, separa-se o histórico (`context_val_df = df_eth_c3.iloc[:-VAL_H]`) dos últimos **36 meses reais** (`test_val_df = df_eth_c3.iloc[-VAL_H:]`), garantindo **zero vazamento** da variável alvo (`target`):
- `context_val_univ`: apenas `["item_id", "timestamp", "target"]` (para o teste univariado e o teste com texto).
- `future_val_cov`: apenas `["item_id", "timestamp", "paridade", "log_sugar"]` no intervalo de teste (sem `target`), passado via `future_df`.

#### b) As 3 chamadas de previsão

1. **Zero-Shot Univariado:**
   ```python
   c3_val_univ = pipeline.predict_df(context_val_univ, prediction_length=VAL_H)
   ```
   Prevê os 36 meses olhando exclusivamente o histórico de demanda de etanol.

2. **Com Covariáveis Futuras (`paridade` e `log_sugar`):**
   ```python
   c3_val_cov = pipeline.predict_df(context_val_df, future_df=future_val_cov, prediction_length=VAL_H)
   ```
   O Chronos-3 lê `paridade` e `log_sugar` no passado (via `context_val_df`) **e** no futuro (via `future_val_cov`), usando *group attention* para relacionar a queda/alta da paridade e do açúcar à demanda de etanol.

3. **Guiado por Texto (`ForecastTexts` + `ItemTranslation` + `Statement`):**
   ```python
   val_texts = ForecastTexts(
       freq="MS",
       prediction_length=VAL_H,
       text_version=TEXT_VERSION,
       items={
           "etanol_hidratado": ItemTranslation(
               cutoff=context_val_univ["timestamp"].max(),
               statements=(
                   Statement(
                       "a temporary negative level shift, occurring at 15 steps into the forecast window, "
                       "returning to the previous baseline 23 steps into the forecast window, "
                       "with a height about 0.15 of the context range.",
                       type="level_shift",
                       episodes=((15, 22),),
                   ),
                   Statement(
                       "a lasting positive level shift, occurring at 26 steps into the forecast window, "
                       "with a height about 0.18 of the context range.",
                       type="level_shift",
                       episodes=((26, VAL_H - 1),),
                   ),
               ),
           )
       },
   )
   val_texts.save("/tmp/etanol_val_texts.json")
   val_texts = ForecastTexts.load("/tmp/etanol_val_texts.json")
   c3_val_text = pipeline.predict_df(context_val_univ, text=val_texts, prediction_length=VAL_H)
   ```
   - `freq="MS"` informa frequência mensal (início do mês) e precisa casar com `timestamp`.
   - `cutoff` precisa ser **exatamente igual** ao último timestamp de `context_val_univ` (se divergir, o Chronos-3 lança erro para evitar usar uma tradução desatualizada).
   - `0.15 of the context range` define a magnitude como 15% da amplitude histórica ($\max - \min$) do contexto.
   - `.save(...)` / `.load(...)` demonstra como persistir a tradução em JSON para reutilização sem repetir chamadas de LLM.
   - O código também deixa comentado o bloco opcional do `BedrockTranslator` caso você queira gerar o `ForecastTexts` automaticamente a partir de texto livre via Claude no Amazon Bedrock.

#### c) Cálculo de métricas
Para cada uma das 3 variantes, `calc_metricas(y_real_c3, df_p["predictions"].values, y_tr_c3)` calcula **MAE (m³)**, **RMSE (m³)**, **MAPE (%)** e **MASE** (comparando a mediana prevista com os valores reais de `test_val_df`), imprime a tabela ordenada por MAPE e gera o gráfico comparativo com a série real sobreposta.

---

### Passo 4 — Previsão Futura até Dezembro de 2030 (`Célula 22`)

Aqui o modelo recebe **100% do histórico observado** (`context_full_univ` e `context_full_cov`) e prevê todos os `H_DIR` meses restantes até `2030-12` em uma única passada direta:

1. **`c3_2030_univ`:** projeção *zero-shot* puramente univariada.
2. **`c3_2030_cov`:** projeção condicionada em `future_2030_cov` (`paridade` e `log_sugar` até `2030-12`).
3. **`c3_2030_exp` (Texto — Cenário Expansão):** injeta um `level_shift` positivo permanente de `0.15` da amplitude a partir do passo `12` (`episodes=((12, H_DIR - 1),)`).
4. **`c3_2030_pressao` (Texto — Cenário Açúcar Alto):** injeta um `level_shift` negativo permanente de `0.18` da amplitude a partir do passo `32` (`episodes=((32, H_DIR - 1),)`).

Por fim, consolida todas as curvas e os quantis `P10`/`P90` no DataFrame `previsao_chronos3_2030`, agrega por ano via `.resample("YS").sum() / 1e6` (Milhões de m³/ano = Bilhões de litros/ano) e plota o comparativo completo até `2030-12`.

---

## 4. Resultados Registrados na Última Execução do Notebook

### Validação (36 meses finais do histórico)

| Variante Chronos-3 | MAE (m³) | RMSE (m³) | MAPE (%) | MASE |
| :--- | ---: | ---: | ---: | ---: |
| **Chronos-3 + Covariáveis (`paridade` / `log_sugar`)** | **259.680** | **271.687** | **14,27%** | **0,978** |
| Chronos-3 Zero-Shot (Univariado) | 317.183 | 339.690 | 17,25% | 1,195 |
| Chronos-3 + Texto (`ForecastTexts`) | 331.030 | 365.025 | 17,99% | 1,247 |

### Projeção Anual até 2030 (Milhões de m³/ano)

| Ano | Meses | Chronos-3 + Covariáveis | Chronos-3 Zero-Shot | Texto Expansão | Texto Açúcar Alto |
| :---: | :---: | ---: | ---: | ---: | ---: |
| 2026 | 2 | 4,23 | 4,35 | 4,23 | 4,21 |
| 2027 | 12 | 23,77 | 23,91 | 24,66 | 24,14 |
| 2028 | 12 | 22,69 | 22,06 | 25,22 | 23,09 |
| 2029 | 12 | 20,62 | 20,49 | 24,32 | 19,84 |
| **2030** | **12** | **19,68** | **19,84** | **24,07** | **17,91** |

> **Ponto de atenção importante sobre as datas na última execução:**  
> Na última versão do notebook, a planilha de demanda (`Dados Demanda Ciclo Otto out26.xlsx`) já vai até **`2026-10`**. Por isso:
> 1. Os últimos `VAL_H = 36` meses da validação passaram a ser **`2023-11` → `2026-10`** (apesar de o título impresso ainda dizer `2021-04 -> 2024-03`). Os passos `15..22` escritos originalmente para o choque de ICMS de `2022–2023` acabaram sendo aplicados sobre **`2025-02` → `2025-09`**, explicando por que o `Chronos-3 + Texto` ficou atrás do `Zero-Shot` nessa execução.
> 2. O horizonte futuro `H_DIR` até `2030-12` passou a ser de **50 meses** (`2026-11` → `2030-12`, sendo 2 meses em 2026 + 4 anos completos `2027–2030`), e o passo `32` do cenário "Açúcar Alto" passou a atuar em **`2029-07`**.
>
> **Boa prática:** sempre calcule os passos dinamicamente a partir de `cutoff` (`(dt.year - cutoff.year) * 12 + (dt.month - cutoff.month) - 1`) e confira a saída de `statements_table(...)` antes de interpretar os resultados.

---

## 5. Resumo Rápido de `Statement`s Suportados pelo Chronos-3

| `type` | Quando usar | Exemplo de `sentence` no padrão `text_version=1` |
| :--- | :--- | :--- |
| `level_shift` | Mudança de patamar permanente ou temporária ($\ge 4$ passos) | `"a lasting positive level shift, occurring at 12 steps into the forecast window, with a height about 0.15 of the context range."` |
| `mean_trend` | Crescimento ou queda gradual ao longo de $D$ passos | `"a positive linear trend starting at 6 steps into the forecast window, lasting 36 steps, with a total change about 0.30 of the context range."` |
| `jump` | Choque pontual curto (1 a 3 passos, ex.: greve) | `"a one-off negative shock, at 8 steps into the forecast window, a one-step impulse, with a peak height around 0.30 of the context range."` |
| `waypoint` | Meta de nível esperado por volta de uma data futura | `"the series is expected to sit about 0.20 of the context range above its current level, reaching it around 24 steps into the forecast window."` |
| `censor` | Limite rígido (piso ou teto de capacidade) | Definir via `floor=...` ou `ceiling=...` junto com a frase correspondente. |
