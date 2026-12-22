import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy import stats
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage

from chronos import Chronos3Pipeline
from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement


# ==============================================================================
# 1) Configurações de entrada e saída
# ==============================================================================
PASTA_IMG = Path("/tmp/chronos3_excel_imgs")
PASTA_IMG.mkdir(parents=True, exist_ok=True)
ARQUIVO_SAIDA = Path("graficos_chronos3.xlsx")
COL_ALVO = "Demanda Etanol Hidratado (m3)"
N_HORIZONTE = 120


# ==============================================================================
# 2) Leitura e tratamento dos dados (idêntico a chronos.ipynb)
# ==============================================================================
demanda = pd.read_excel(
    "data/Dados Demanda Ciclo Otto out26 (1).xlsx",
    sheet_name="Demanda Ciclo Otto (ANP)",
)
demanda["Unnamed: 0"] = pd.to_datetime(demanda["Unnamed: 0"])
demanda = demanda.rename(columns={"Unnamed: 0": "Data"}).set_index("Data")

producao = pd.read_excel("data/Produção de Etanol.xlsx")
producao["Unnamed: 0"] = pd.to_datetime(producao["Unnamed: 0"])
producao = producao.rename(columns={"Unnamed: 0": "Data"}).set_index("Data")

preco_raw = pd.read_excel("data/semanal-brasil-desde-2013.xlsx", skiprows=17)
preco_raw["DATA INICIAL"] = pd.to_datetime(preco_raw["DATA INICIAL"])
preco_raw["PREÇO MÉDIO REVENDA"] = pd.to_numeric(
    preco_raw["PREÇO MÉDIO REVENDA"], errors="coerce"
)
preco = (
    preco_raw[preco_raw["PRODUTO"].isin(["ETANOL HIDRATADO", "GASOLINA COMUM"])]
    .pivot(index="DATA INICIAL", columns="PRODUTO", values="PREÇO MÉDIO REVENDA")
    .rename(columns={
        "ETANOL HIDRATADO": "Preço Etanol Hidratado (R$/l)",
        "GASOLINA COMUM": "Preço Gasolina Comum (R$/l)",
    })
    .resample("MS")
    .mean()
    .loc["2013-01-01":]
    .interpolate(method="time")
)
preco.index.name = "Data"
preco.columns.name = None

acucar_raw = pd.read_excel(
    "data/CMO-Historical-Data-Monthly.xlsx",
    sheet_name="Monthly Prices",
    header=4,
    usecols=["Unnamed: 0", "Sugar, world"],
)
acucar_raw = acucar_raw.iloc[1:].copy()
acucar_raw["Data"] = pd.to_datetime(
    acucar_raw["Unnamed: 0"], format="%YM%m", errors="coerce"
)
acucar_raw["Preço Açúcar Internacional (US$/kg)"] = pd.to_numeric(
    acucar_raw["Sugar, world"], errors="coerce"
)
preco_acucar = (
    acucar_raw.dropna(subset=["Data"])
    .set_index("Data")[["Preço Açúcar Internacional (US$/kg)"]]
)
preco_acucar = preco_acucar[preco_acucar.index >= "2010-01-01"]


# ==============================================================================
# 3) Dummy única de choques e série sem choques (interpolação linear)
# ==============================================================================
etanol_choques = demanda[[COL_ALVO]].copy()
intervalos_choque = [
    ("2011-03-01", "2011-05-01"),
    ("2017-01-01", "2017-04-01"),
    ("2020-03-01", "2020-06-01"),
    ("2021-11-01", "2022-02-01"),
]
etanol_choques["evento_choque"] = 0
for ini, fim in intervalos_choque:
    etanol_choques.loc[ini:fim, "evento_choque"] = 1

etanol_sem_choques = etanol_choques[[COL_ALVO]].copy()
mask_choque = etanol_choques["evento_choque"] == 1
etanol_sem_choques.loc[mask_choque, COL_ALVO] = np.nan
etanol_sem_choques[COL_ALVO] = etanol_sem_choques[COL_ALVO].interpolate(method="linear")


# ==============================================================================
# 4) Separação Treino (85%) / Validação (15%) sem vazamento futuro
# ==============================================================================
n_total = len(demanda)
n_teste = int(round(n_total * 0.15))
n_treino = n_total - n_teste

datas_treino = demanda.index[:n_treino]
datas_teste = demanda.index[n_treino:]
cutoff_treino = datas_treino[-1]
y_real_teste = demanda.loc[datas_teste, COL_ALVO].values.astype(float)

cov_treino = pd.DataFrame(index=datas_treino)
cov_treino["gasolina_demanda"] = demanda.loc[datas_treino, "Demanda Gasolina C (m3)"]
cov_treino["ciclo_otto_demanda"] = demanda.loc[
    datas_treino, "Demanda Ciclo Otto (m3 gasolina equivalente)"
]
cov_treino["preco_etanol"] = preco["Preço Etanol Hidratado (R$/l)"].reindex(datas_treino)
cov_treino["preco_gasolina"] = preco["Preço Gasolina Comum (R$/l)"].reindex(datas_treino)
cov_treino["paridade_preco"] = cov_treino["preco_etanol"] / cov_treino["preco_gasolina"]
cov_treino["preco_acucar"] = preco_acucar[
    "Preço Açúcar Internacional (US$/kg)"
].reindex(datas_treino)
cov_treino["prod_etanol"] = producao["Produção de Etanol (m3)"].reindex(datas_treino)
cov_treino["prod_acucar"] = producao["Produção de Açúcar (ton)"].reindex(datas_treino)
choque_treino = etanol_choques.loc[datas_treino, "evento_choque"].astype(float)


# ==============================================================================
# 5) Carregamento do Chronos-3 e previsões dos 6 cenários a partir do treino
# ==============================================================================
pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-base", device_map="cpu")
text_version = pipeline.model.text_config.text_version

# Contextos Zero-Shot (estritamente treino)
contexto_1 = pd.DataFrame({
    "item_id": "etanol",
    "timestamp": datas_treino,
    "target": demanda.loc[datas_treino, COL_ALVO].values.astype(float),
})

contexto_2 = contexto_1.copy()
for c in cov_treino.columns:
    contexto_2[c] = cov_treino[c].values
contexto_2["evento_choque"] = choque_treino.values

contexto_3 = pd.DataFrame({
    "item_id": "etanol",
    "timestamp": datas_treino,
    "target": etanol_sem_choques.loc[datas_treino, COL_ALVO].values.astype(float),
})

contexto_4 = contexto_3.copy()
for c in cov_treino.columns:
    contexto_4[c] = cov_treino[c].values

prev_1 = pipeline.predict_df(contexto_1, prediction_length=N_HORIZONTE)
prev_2 = pipeline.predict_df(contexto_2, prediction_length=N_HORIZONTE)
prev_3 = pipeline.predict_df(contexto_3, prediction_length=N_HORIZONTE)
prev_4 = pipeline.predict_df(contexto_4, prediction_length=N_HORIZONTE)

# Statements dos choques passados (calculados estritamente no treino)
serie_eth_treino = demanda.loc[datas_treino, COL_ALVO]
amplitude_ctx = float(serie_eth_treino.max() - serie_eth_treino.min())
media_ctx = float(serie_eth_treino.mean())

choques_passados_info = [
    ("2010-12-01", "2011-05-01"),
    ("2016-10-01", "2017-06-01"),
    ("2020-03-01", "2021-12-01"),
    ("2022-01-01", "2022-12-01"),
]

statements_passado = []
for ini_str, fim_str in choques_passados_info:
    dt_ini = pd.Timestamp(ini_str)
    dt_fim = pd.Timestamp(fim_str)
    step_ini = (dt_ini.year - cutoff_treino.year) * 12 + (dt_ini.month - cutoff_treino.month) - 1
    step_fim = (dt_fim.year - cutoff_treino.year) * 12 + (dt_fim.month - cutoff_treino.month) - 1
    step_volta = step_fim + 1
    min_choque = float(serie_eth_treino.loc[dt_ini:dt_fim].min())
    altura_rel = max(0.05, min(0.60, (media_ctx - min_choque) / amplitude_ctx))
    frase = (
        f"a temporary negative level shift, occurring at {abs(step_ini)} steps before the forecast window, "
        f"returning to the previous baseline {abs(step_volta)} steps before the forecast window, "
        f"with a height about {altura_rel:.2f} of the context range."
    )
    statements_passado.append(
        Statement(frase, type="level_shift", episodes=((step_ini, step_fim),))
    )
statements_passado = tuple(statements_passado)

# Eventos especiais em 2026/2027 (jan/2026 a dez/2027)
dt_ev_ini = pd.Timestamp("2026-01-01")
dt_ev_fim = pd.Timestamp("2027-12-01")
step_ev_ini = (dt_ev_ini.year - cutoff_treino.year) * 12 + (dt_ev_ini.month - cutoff_treino.month) - 1
step_ev_fim = (dt_ev_fim.year - cutoff_treino.year) * 12 + (dt_ev_fim.month - cutoff_treino.month) - 1
duracao_ev = step_ev_fim - step_ev_ini + 1

stmt_favoravel = Statement(
    f"a positive linear trend starting at {step_ev_ini} steps into the forecast window, "
    f"lasting {duracao_ev} steps, with a total change about 0.20 of the context range.",
    type="mean_trend",
    episodes=((step_ev_ini, step_ev_fim),),
)
texto_favoravel = ForecastTexts(
    freq="MS",
    prediction_length=N_HORIZONTE,
    text_version=text_version,
    items={"etanol": ItemTranslation(cutoff=cutoff_treino, statements=statements_passado + (stmt_favoravel,))},
)

stmt_negativo = Statement(
    f"a temporary negative level shift, occurring at {step_ev_ini} steps into the forecast window, "
    f"returning to the previous baseline {step_ev_fim + 1} steps into the forecast window, "
    "with a height about 0.18 of the context range.",
    type="level_shift",
    episodes=((step_ev_ini, step_ev_fim),),
)
texto_negativo = ForecastTexts(
    freq="MS",
    prediction_length=N_HORIZONTE,
    text_version=text_version,
    items={"etanol": ItemTranslation(cutoff=cutoff_treino, statements=statements_passado + (stmt_negativo,))},
)

contexto_texto_cov = contexto_2.copy()
contexto_texto_cov["prod_etanol_lag3"] = cov_treino["prod_etanol"].shift(3).values
contexto_texto_cov["prod_etanol_lag6"] = cov_treino["prod_etanol"].shift(6).values

prev_txt_favoravel = pipeline.predict_df(
    contexto_texto_cov, text=texto_favoravel, prediction_length=N_HORIZONTE
)
prev_txt_negativo = pipeline.predict_df(
    contexto_texto_cov, text=texto_negativo, prediction_length=N_HORIZONTE
)


# ==============================================================================
# 6) Geração dos 12 gráficos (6 previsões + 6 análises de resíduos separadas)
#    e montagem da planilha Excel SOMENTE com os gráficos (zero texto/números)
# ==============================================================================
cenarios_6 = [
    ("1. Zero-Shot: Série normal",                   prev_1,             "tab:purple", False),
    ("2. Zero-Shot: Normal + covariáveis + choques", prev_2,             "tab:orange", False),
    ("3. Zero-Shot: Série sem choques",              prev_3,             "tab:green",  False),
    ("4. Zero-Shot: Sem choques + covariáveis",      prev_4,             "tab:red",    False),
    ("5. Texto: Passado + 26/27 Favorável",          prev_txt_favoravel, "darkgreen",  True),
    ("6. Texto: Passado + 26/27 Negativo",           prev_txt_negativo,  "firebrick",  True),
]

wb = Workbook()
ws = wb.active
ws.title = "Graficos"

# Dimensões padronizadas na planilha (lado a lado, sem sobreposição)
LARGURA_IMG = 760
ALTURA_IMG = 320
COL_PREVISAO = "A"
COL_RESIDUOS = "N"
LINHA_INICIAL = 2
PASSO_LINHAS = 18

for idx_c, (nome_c, df_prev, cor, marcar_ev) in enumerate(cenarios_6, start=1):
    y_hat_val = df_prev["predictions"].values[:n_teste]
    residuo = y_real_teste - y_hat_val
    res_m = residuo / 1e6
    mape_val = float(np.mean(np.abs(residuo / y_real_teste)) * 100)
    media_m = float(np.mean(res_m))
    dp_m = float(np.std(res_m, ddof=1))
    skew_val = float(stats.skew(res_m))
    _, p_shapiro = stats.shapiro(res_m)

    # --- Gráfico A: Previsão individual (sem "Previsão 10 anos" e sem RMSE) ---
    path_prev = PASTA_IMG / f"cenario_{idx_c}_previsao.png"
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.plot(
        datas_treino, demanda.loc[datas_treino, COL_ALVO] / 1e6,
        color="tab:blue", lw=1.5, label="Treino (2010–2024)",
    )
    ax.plot(
        datas_teste, y_real_teste / 1e6,
        color="black", lw=1.9, label="Validação Real (2024–2026)",
    )
    ax.plot(
        df_prev["timestamp"], df_prev["predictions"] / 1e6,
        color=cor, lw=2.1, label="Previsão (Mediana)",
    )
    ax.fill_between(
        df_prev["timestamp"], df_prev["0.1"] / 1e6, df_prev["0.9"] / 1e6,
        color=cor, alpha=0.15, label="Intervalo P10–P90",
    )
    if marcar_ev:
        ax.axvspan(
            dt_ev_ini, dt_ev_fim, color="gold", alpha=0.15, label="Eventos 2026/2027"
        )
    ax.axvline(cutoff_treino, color="gray", ls="--", lw=1.1)
    ax.set_title(f"{nome_c} (MAPE: {mape_val:.2f}%)", fontweight="bold")
    ax.set_ylabel("Demanda (Milhões m³/mês)")
    ax.set_xlabel("Data")
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(path_prev, dpi=150)
    plt.close(fig)

    # --- Gráfico B: Análise de Resíduos separada (cor padrão azul em tudo) ---
    path_res = PASTA_IMG / f"cenario_{idx_c}_residuos.png"
    fig = plt.figure(figsize=(10.5, 4.4))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 1.0], wspace=0.25)

    ax_res = fig.add_subplot(gs[0, 0])
    ax_res.plot(datas_teste, res_m, color="tab:blue", lw=1.9, label="Resíduo (Real − Previsto)")
    ax_res.fill_between(datas_teste, 0, res_m, color="tab:blue", alpha=0.18)
    ax_res.axhline(0.0, color="black", ls="--", lw=1.1)
    ax_res.axhline(media_m, color="tab:blue", ls=":", lw=1.5, label=f"Viés médio ({media_m:+.3f} Mm³)")
    ax_res.set_title(f"Resíduos na Validação ({datas_teste[0].strftime('%Y-%m')} a {datas_teste[-1].strftime('%Y-%m')})")
    ax_res.set_ylabel("Resíduo (Milhões m³)")
    ax_res.set_xlabel("Data")
    ax_res.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax_res.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_res.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax_res.grid(alpha=0.25)

    ax_dist = fig.add_subplot(gs[0, 1])
    ax_dist.hist(
        res_m, bins=10, density=True, color="tab:blue",
        alpha=0.40, edgecolor="white", label="Histograma",
    )
    x_grid = np.linspace(res_m.min() - 0.5 * dp_m, res_m.max() + 0.5 * dp_m, 200)
    kde = stats.gaussian_kde(res_m)
    ax_dist.plot(x_grid, kde(x_grid), color="tab:blue", lw=2.0, label="Densidade (KDE)")
    ax_dist.plot(
        x_grid, stats.norm.pdf(x_grid, media_m, dp_m),
        color="black", ls="--", lw=1.3, label="Normal teórica",
    )
    ax_dist.axvline(0.0, color="black", ls=":", lw=1.1)
    ax_dist.axvline(media_m, color="tab:blue", ls="-.", lw=1.4, label=f"Média = {media_m:+.3f}")
    ax_dist.set_title(f"Distribuição | DP={dp_m:.3f} | Skew={skew_val:+.2f} | Shapiro p={p_shapiro:.3f}", fontsize=9.5)
    ax_dist.set_xlabel("Resíduo (Milhões m³)")
    ax_dist.set_ylabel("Densidade")
    ax_dist.legend(frameon=False, fontsize=8, loc="upper left")
    ax_dist.grid(alpha=0.25)

    fig.suptitle(f"Análise de Resíduos — {nome_c} (MAPE: {mape_val:.2f}%)", fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.14)
    fig.savefig(path_res, dpi=150)
    plt.close(fig)

    # Insere os dois gráficos lado a lado na planilha (nenhum texto ou número nas células)
    linha_atual = LINHA_INICIAL + (idx_c - 1) * PASSO_LINHAS

    img_prev = XLImage(str(path_prev))
    img_prev.width = LARGURA_IMG
    img_prev.height = ALTURA_IMG
    ws.add_image(img_prev, f"{COL_PREVISAO}{linha_atual}")

    img_res = XLImage(str(path_res))
    img_res.width = LARGURA_IMG
    img_res.height = ALTURA_IMG
    ws.add_image(img_res, f"{COL_RESIDUOS}{linha_atual}")

wb.save(ARQUIVO_SAIDA)
print(f"Planilha salva com sucesso: {ARQUIVO_SAIDA.resolve()}")
print(f"Total de gráficos inseridos: {len(ws._images)} (células preenchidas: {ws.max_row if ws.max_row > 1 or ws['A1'].value is not None else 0})")
