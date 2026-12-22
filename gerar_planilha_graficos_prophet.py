import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import optuna
import pandas as pd
from scipy import stats
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage

from darts import TimeSeries
from darts.models import Prophet
from darts.metrics import mape

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


# ==============================================================================
# 1) Configurações de entrada e saída
# ==============================================================================
PASTA_IMG = Path("/tmp/prophet_excel_imgs")
PASTA_IMG.mkdir(parents=True, exist_ok=True)
ARQUIVO_SAIDA = Path("graficos_prophet.xlsx")
COL_ALVO = "Demanda Etanol Hidratado (m3)"
PARTICAO = 0.85
N_HORIZONTE = 120
N_TRIALS = 150


# ==============================================================================
# 2) Leitura e tratamento dos dados (idêntico a prophet.ipynb)
# ==============================================================================
demanda = pd.read_excel(
    "data/Dados Demanda Ciclo Otto out26 (1).xlsx",
    sheet_name="Demanda Ciclo Otto (ANP)",
)
demanda["Unnamed: 0"] = pd.to_datetime(demanda["Unnamed: 0"])
demanda = demanda.rename(columns={"Unnamed: 0": "Data"}).set_index("Data")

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
# 3) Dummy única de choques e série interpolada sem choques
# ==============================================================================
etanol_choques = demanda[[COL_ALVO]].copy()
eventos_choque = {
    "choque_2011": ("2011-03-01", "2011-05-01"),
    "choque_2017": ("2017-01-01", "2017-04-01"),
    "choque_2020": ("2020-03-01", "2020-06-01"),
    "choque_2022": ("2021-11-01", "2022-02-01"),
}
for nome, (ini, fim) in eventos_choque.items():
    etanol_choques[nome] = (
        (etanol_choques.index >= ini) & (etanol_choques.index <= fim)
    ).astype(int)
etanol_choques["evento_choque"] = etanol_choques[list(eventos_choque.keys())].max(axis=1)

etanol_sem_choques = etanol_choques[[COL_ALVO]].copy()
mask_choque = etanol_choques["evento_choque"] == 1
etanol_sem_choques.loc[mask_choque, COL_ALVO] = np.nan
etanol_sem_choques[COL_ALVO] = etanol_sem_choques[COL_ALVO].interpolate(method="linear")


# ==============================================================================
# 4) Divisão Treino (85%) / Validação (15%) e covariáveis futuras sem vazamento
# ==============================================================================
ts_orig = TimeSeries.from_dataframe(
    demanda.reset_index(), time_col="Data", value_cols=COL_ALVO, freq="MS"
)
ts_interp = TimeSeries.from_dataframe(
    etanol_sem_choques.reset_index(), time_col="Data", value_cols=COL_ALVO, freq="MS"
)

train_orig, val_real = ts_orig.split_before(PARTICAO)
train_interp, _ = ts_interp.split_before(PARTICAO)

datas_treino = train_orig.time_index
datas_val = val_real.time_index
cutoff_treino = datas_treino[-1]
n_val = len(val_real)
y_real_val = val_real.values().flatten().astype(float)

datas_futuro = pd.date_range(
    cutoff_treino + pd.DateOffset(months=1), periods=N_HORIZONTE, freq="MS"
)
datas_all = datas_treino.union(datas_futuro)

# Projeções auxiliares das covariáveis ajustadas ESTRITAMENTE no treino
s_gas_tr = demanda.loc[datas_treino, "Demanda Gasolina C (m3)"]
m_gas = Prophet(growth="linear", changepoint_prior_scale=0.02, country_holidays="BR")
m_gas.fit(TimeSeries.from_series(s_gas_tr, freq="MS"))
gas_all = pd.concat([s_gas_tr, m_gas.predict(N_HORIZONTE).to_series()])

s_acucar_tr = preco_acucar.loc[datas_treino, "Preço Açúcar Internacional (US$/kg)"]
m_acucar = Prophet(growth="flat")
m_acucar.fit(TimeSeries.from_series(s_acucar_tr, freq="MS"))
acucar_all = pd.concat([s_acucar_tr, m_acucar.predict(N_HORIZONTE).to_series()])

s_par_disp = (
    preco["Preço Etanol Hidratado (R$/l)"] / preco["Preço Gasolina Comum (R$/l)"]
).loc[:cutoff_treino]
m_par = Prophet(growth="flat")
m_par.fit(TimeSeries.from_series(s_par_disp, freq="MS"))
s_par_tr = s_par_disp.reindex(datas_treino).bfill()
par_all = pd.concat([s_par_tr, m_par.predict(N_HORIZONTE).to_series()])

choque_all = pd.Series(0.0, index=datas_all)
choque_all.loc[datas_treino] = etanol_choques.loc[datas_treino, "evento_choque"].astype(float).values

df_cov_c1 = pd.DataFrame({
    "gasolina_demanda": gas_all.values,
    "preco_acucar": acucar_all.values,
    "paridade_preco": par_all.values,
    "evento_choque": choque_all.values,
}, index=datas_all)
df_cov_c3 = df_cov_c1.drop(columns=["evento_choque"]).copy()

for df_c in (df_cov_c1, df_cov_c3):
    for col_c in ["gasolina_demanda", "preco_acucar", "paridade_preco"]:
        mu_tr = df_c.loc[datas_treino, col_c].mean()
        sd_tr = df_c.loc[datas_treino, col_c].std()
        df_c[col_c] = (df_c[col_c] - mu_tr) / sd_tr

cov_ts_c1 = TimeSeries.from_dataframe(df_cov_c1, freq="MS")
cov_ts_c3 = TimeSeries.from_dataframe(df_cov_c3, freq="MS")


# ==============================================================================
# 5) Otimização Prophet + Optuna e previsões dos 3 cenários a partir do treino
# ==============================================================================
# Cenário 1: Multivariada (Original + Covariáveis + Choques)
best_model_c1 = None
best_mape_c1 = float("inf")

def objective_c1(trial):
    global best_model_c1, best_mape_c1
    add_seasonalities = {
        "name": "Arick",
        "seasonal_periods": trial.suggest_int("seasonal_periods", 100, 120),
        "fourier_order": trial.suggest_int("fourier_order", 1, 10),
        "mode": trial.suggest_categorical("mode", ["additive", "multiplicative"]),
    }
    country_holidays = trial.suggest_categorical("country_holiday", ["BR", None])
    changepoint_prior_scale = trial.suggest_float("changepoint_prior_scale", 0.01, 0.12, log=True)
    model = Prophet(
        add_seasonalities=add_seasonalities,
        changepoint_prior_scale=changepoint_prior_scale,
        country_holidays=country_holidays,
        growth="linear",
    )
    model.fit(train_orig, future_covariates=cov_ts_c1)
    erro = mape(val_real, model.predict(n_val, future_covariates=cov_ts_c1))
    if erro < best_mape_c1:
        best_mape_c1 = erro
        best_model_c1 = model
    return erro

study_c1 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study_c1.optimize(objective_c1, n_trials=N_TRIALS)
pred_c1 = best_model_c1.predict(N_HORIZONTE, future_covariates=cov_ts_c1, num_samples=100)

# Cenário 2: Univariada com Série Interpolada (Sem Choques)
best_model_c2 = None
best_mape_c2 = float("inf")

def objective_c2(trial):
    global best_model_c2, best_mape_c2
    add_seasonalities = {
        "name": "Arick",
        "seasonal_periods": trial.suggest_int("seasonal_periods", 100, 120),
        "fourier_order": trial.suggest_int("fourier_order", 1, 10),
        "mode": trial.suggest_categorical("mode", ["additive", "multiplicative"]),
    }
    country_holidays = trial.suggest_categorical("country_holiday", ["BR", None])
    changepoint_prior_scale = trial.suggest_float("changepoint_prior_scale", 0.01, 0.12, log=True)
    model = Prophet(
        add_seasonalities=add_seasonalities,
        changepoint_prior_scale=changepoint_prior_scale,
        country_holidays=country_holidays,
        growth="linear",
    )
    model.fit(train_interp)
    erro = mape(val_real, model.predict(n_val))
    if erro < best_mape_c2:
        best_mape_c2 = erro
        best_model_c2 = model
    return erro

study_c2 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study_c2.optimize(objective_c2, n_trials=N_TRIALS)
pred_c2 = best_model_c2.predict(N_HORIZONTE, num_samples=100)

# Cenário 3: Multivariada com Série Interpolada (Sem Choques + Covariáveis)
best_model_c3 = None
best_mape_c3 = float("inf")

def objective_c3(trial):
    global best_model_c3, best_mape_c3
    add_seasonalities = {
        "name": "Arick",
        "seasonal_periods": trial.suggest_int("seasonal_periods", 100, 120),
        "fourier_order": trial.suggest_int("fourier_order", 1, 10),
        "mode": trial.suggest_categorical("mode", ["additive", "multiplicative"]),
    }
    country_holidays = trial.suggest_categorical("country_holiday", ["BR", None])
    changepoint_prior_scale = trial.suggest_float("changepoint_prior_scale", 0.01, 0.12, log=True)
    model = Prophet(
        add_seasonalities=add_seasonalities,
        changepoint_prior_scale=changepoint_prior_scale,
        country_holidays=country_holidays,
        growth="linear",
    )
    model.fit(train_interp, future_covariates=cov_ts_c3)
    erro = mape(val_real, model.predict(n_val, future_covariates=cov_ts_c3))
    if erro < best_mape_c3:
        best_mape_c3 = erro
        best_model_c3 = model
    return erro

study_c3 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study_c3.optimize(objective_c3, n_trials=N_TRIALS)
pred_c3 = best_model_c3.predict(N_HORIZONTE, future_covariates=cov_ts_c3, num_samples=100)


# ==============================================================================
# 6) Geração dos 6 gráficos (3 previsões + 3 análises de resíduos separadas)
#    e montagem da planilha Excel SOMENTE com os gráficos (zero texto/números)
# ==============================================================================
cenarios_3 = [
    ("1. Prophet: Multivariada (Original + Cov + Choques)", pred_c1, "tab:orange"),
    ("2. Prophet: Univariada (Série Interpolada)",          pred_c2, "tab:green"),
    ("3. Prophet: Multivariada (Série Interpolada + Cov)",  pred_c3, "tab:red"),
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

for idx_c, (nome_c, ts_pred, cor) in enumerate(cenarios_3, start=1):
    med_s = ts_pred.quantile(0.5)
    p05_s = ts_pred.quantile(0.05)
    p95_s = ts_pred.quantile(0.95)

    y_hat_val = med_s.values().flatten()[:n_val]
    residuo = y_real_val - y_hat_val
    res_m = residuo / 1e6
    mape_val = float(np.mean(np.abs(residuo / y_real_val)) * 100)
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
        datas_val, y_real_val / 1e6,
        color="black", lw=1.9, label="Validação Real (2024–2026)",
    )
    ax.plot(
        med_s.time_index, med_s.values().flatten() / 1e6,
        color=cor, lw=2.1, label="Previsão (Mediana)",
    )
    ax.fill_between(
        med_s.time_index, p05_s.values().flatten() / 1e6, p95_s.values().flatten() / 1e6,
        color=cor, alpha=0.16, label="Intervalo P05–P95",
    )
    ax.axvline(cutoff_treino, color="gray", ls="--", lw=1.1)
    ax.set_title(f"{nome_c} (MAPE: {mape_val:.2f}%)", fontweight="bold")
    ax.set_ylabel("Demanda (Milhões m³/mês)")
    ax.set_xlabel("Data")
    ax.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(path_prev, dpi=150)
    plt.close(fig)

    # --- Gráfico B: Análise de Resíduos separada (cor padrão azul em tudo) ---
    path_res = PASTA_IMG / f"cenario_{idx_c}_residuos.png"
    fig = plt.figure(figsize=(10.5, 4.4))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 1.0], wspace=0.25)

    ax_res = fig.add_subplot(gs[0, 0])
    ax_res.plot(datas_val, res_m, color="tab:blue", lw=1.9, label="Resíduo (Real − Previsto)")
    ax_res.fill_between(datas_val, 0, res_m, color="tab:blue", alpha=0.18)
    ax_res.axhline(0.0, color="black", ls="--", lw=1.1)
    ax_res.axhline(media_m, color="tab:blue", ls=":", lw=1.5, label=f"Viés médio ({media_m:+.3f} Mm³)")
    ax_res.set_title(f"Resíduos na Validação ({datas_val[0].strftime('%Y-%m')} a {datas_val[-1].strftime('%Y-%m')})")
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
print(f"Total de gráficos inseridos: {len(ws._images)} (células preenchidas: {sum(1 for r in ws.iter_rows(values_only=True) for v in r if v is not None)})")
