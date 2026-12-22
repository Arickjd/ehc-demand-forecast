import os
import io
import certifi
import time
import optuna
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configurações Globais (Ignorar warnings e GUI)
warnings.filterwarnings("ignore")
plt.switch_backend('Agg')
optuna.logging.set_verbosity(optuna.logging.WARNING)

from typing import Dict, Union, List
from PIL import Image as PILImage
from matplotlib.figure import Figure
from openpyxl import Workbook
from openpyxl.worksheet.worksheet import Worksheet
from openpyxl.drawing.image import Image as OpenPyxlImage
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter
from openpyxl.styles import PatternFill, Font, Alignment
from darts.timeseries import TimeSeries
from darts.models import Prophet
from darts.metrics import mape
from darts.dataprocessing.transformers import MinTReconciliator
from darts.utils.statistics import plot_residuals_analysis
from sklearn.metrics import mean_absolute_percentage_error
from timesfm3 import TimesFM3Forecaster

# Criação/Verificação das pastas do projeto
PATH_DATA = "data"
PATH_PLOTS = "plots"
PATH_CSVS = "csvs"

MODEL_PATH_FOUNDATION = "../timesfm-3.0-pytorch"

print("PWD:", os.getcwd())
print("TimesFM existe?", os.path.exists(MODEL_PATH_FOUNDATION))

os.makedirs(PATH_PLOTS, exist_ok=True)
os.makedirs(PATH_CSVS, exist_ok=True)

if not os.path.exists(PATH_DATA):
    print(f"Erro: A pasta '{PATH_DATA}' não foi encontrada no diretório atual.")
    print(f"Por favor, crie a pasta '{PATH_DATA}' e coloque o arquivo Excel dentro dela.")
    exit(1)

# Estrutura auxiliar para Excel

class ExcelBuilder:
    def __init__(self, output_path: str) -> None:
        self.output_path = output_path
        self.workbook = Workbook()
        self.sheets: Dict[str, Worksheet] = {}
        self.current_row: Dict[str, int] = {}
        if "Sheet" in self.workbook.sheetnames:
            self.workbook.remove(self.workbook["Sheet"])

    def create_sheet(self, sheet_name: str) -> "ExcelBuilder":
        if sheet_name not in self.workbook.sheetnames:
            self.sheets[sheet_name] = self.workbook.create_sheet(sheet_name)
            self.current_row[sheet_name] = 1
        return self

    def create_sheets(self, sheet_names: List[str]) -> "ExcelBuilder":
        for sheet_name in sheet_names:
            self.create_sheet(sheet_name)
        return self

    def _write_header(self, ws, title, num_cols, start_col, current_row,
                      title_fill_color="808080", columns_fill_color="B0B0B0") -> int:
        ws.cell(row=current_row, column=start_col + 1, value=title).fill = PatternFill(
            patternType="solid", fgColor=title_fill_color
        )
        ws.cell(row=current_row, column=start_col + 1).font = Font(bold=True, color="FFFFFF", size=12)
        ws.cell(row=current_row, column=start_col + 1).alignment = Alignment(horizontal="center", vertical="center")

        ws.merge_cells(
            f"{get_column_letter(start_col + 1)}{current_row}:{get_column_letter(start_col + num_cols)}{current_row}"
        )
        ws.row_dimensions[current_row].height = 20

        for c_idx in range(start_col + 1, start_col + num_cols + 1):
            cell = ws.cell(row=current_row + 1, column=c_idx)
            cell.fill = PatternFill(patternType="solid", fgColor=columns_fill_color)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center")

        return current_row + 1

    def add_dataframe_figure_pair(self, sheet_name, dataframe, figure, title="",
                                  start_col=0, image_col_offset=6, row_gap=15,
                                  title_fill_color="808080", columns_fill_color="B0B0B0") -> "ExcelBuilder":
        if sheet_name not in self.sheets:
            raise ValueError(f"A aba '{sheet_name}' não existe.")

        ws = self.sheets[sheet_name]
        current_row = self.current_row[sheet_name]

        if title:
            data_start_row = self._write_header(
                ws, title, len(dataframe.columns), start_col, current_row,
                title_fill_color, columns_fill_color
            ) + 1

            for c_idx, col_name in enumerate(dataframe.columns, start=start_col + 1):
                ws.cell(row=data_start_row - 1, column=c_idx, value=col_name)

            for r_idx, row in enumerate(dataframe_to_rows(dataframe, index=False, header=False), start=data_start_row):
                for c_idx, value in enumerate(row, start=start_col + 1):
                    ws.cell(row=r_idx, column=c_idx, value=value)
        else:
            for r_idx, row in enumerate(dataframe_to_rows(dataframe, index=False, header=True), start=current_row):
                for c_idx, value in enumerate(row, start=start_col + 1):
                    ws.cell(row=r_idx, column=c_idx, value=value)

        self._adjust_column_widths(ws, dataframe, start_col, title)

        if isinstance(figure, str):
            figure = PILImage.open(figure)
        if not isinstance(figure, PILImage.Image):
            buf = io.BytesIO()
            figure.savefig(buf, format="png", bbox_inches="tight")
            buf.seek(0)
            figure = PILImage.open(buf)

        image_buf = io.BytesIO()
        figure.save(image_buf, format="PNG")
        image_buf.seek(0)
        img = OpenPyxlImage(image_buf)

        ws.add_image(img, f"{get_column_letter(start_col + image_col_offset + 1)}{current_row}")
        self.current_row[sheet_name] = current_row + ((2 if title else 0) + len(dataframe)) + row_gap + 1
        return self

    def _adjust_column_widths(self, worksheet, dataframe, start_col, title="") -> None:
        num_cols = len(dataframe.columns)
        for col_idx, column in enumerate(dataframe.columns, start=start_col):
            col_letter = get_column_letter(col_idx + 1)
            max_length = max(len(str(column)), *(len(str(x)) for x in dataframe[column]))
            if title:
                max_length = max(max_length, (len(title) // num_cols) + 2)
            worksheet.column_dimensions[col_letter].width = max_length + 2

    def save(self) -> None:
        self.workbook.save(self.output_path)

    def close(self) -> None:
        if hasattr(self, "workbook"):
            self.workbook.close()

def tabela_residuos(observado, previsto):
    """Alinha por mês; futuro e pares não finitos não têm resíduo."""
    def mensal(s):
        s = s.copy()
        s.index = pd.to_datetime(s.index).to_period("M")
        if s.index.has_duplicates:
            raise ValueError("Mais de um valor por mês na análise de resíduos.")
        return s
    pares = pd.concat(
        [mensal(observado).rename("Observado"),
         mensal(previsto).rename("Previsão")], axis=1, join="inner"
    ).sort_index().replace([np.inf, -np.inf], np.nan).dropna()
    pares.index = pares.index.to_timestamp()
    pares.index.name = "Data"
    return completar_residuos(pares.reset_index())


def completar_residuos(pares):
    pares = pares.copy()
    pares["Resíduo"] = pares["Observado"] - pares["Previsão"]
    pares["Erro Absoluto"] = pares["Resíduo"].abs()
    pares["Resíduo (%)"] = (
        100 * pares["Resíduo"] / pares["Observado"].replace(0, np.nan)
    )
    return pares


def figura_residuos(tabela, titulo):
    """Usa o layout nativo da Darts para os resíduos mensais da validação."""
    if len(tabela) < 2:
        fig, ax = plt.subplots(figsize=(15, 7))
        ax.axis("off")
        ax.text(
            0.5, 0.5,
            "São necessárias pelo menos duas observações para analisar os resíduos.",
            ha="center", va="center", transform=ax.transAxes,
        )
        fig.suptitle(titulo)
        return fig

    dados = tabela[["Data", "Resíduo"]].copy().sort_values("Data")
    dados["Data"] = pd.to_datetime(dados["Data"])
    if not np.isfinite(dados["Resíduo"].to_numpy(dtype=float)).all():
        raise ValueError("Os resíduos devem conter apenas valores finitos.")
    esperado = pd.date_range(dados["Data"].iloc[0], periods=len(dados), freq="MS")
    if not pd.DatetimeIndex(dados["Data"]).equals(esperado):
        raise ValueError("A análise de resíduos requer meses consecutivos, sem duplicatas.")

    residuos = TimeSeries.from_dataframe(
        dados, time_col="Data", value_cols="Resíduo", freq="MS"
    )
    # A Darts cria a própria figura: capturá-la depois evita salvar uma figura vazia.
    # O cálculo continua observado - mediana prevista, sem novo treino do modelo.
    plot_residuals_analysis(
        residuos,
        num_bins=20,
        fill_nan=False,
        default_formatting=True,
        acf_max_lag=min(24, len(residuos) - 1),
    )
    fig = plt.gcf()
    fig.set_size_inches(15, 7, forward=True)
    fig.suptitle(titulo)
    return fig


def adicionar_analise_residuos(builder, series_dict, predictions_dict, particao):
    """Resíduos da mediana do Prophet de gasolina e etanol na validação.

    Reutiliza as previsões do estudo, sem novo treino.
    Não equivale ao backtest móvel de um passo de model.residuals().
    """
    aba = "Análise de Resíduos"
    builder.create_sheet(aba)
    ws = builder.sheets[aba]
    notas = [
        "Resíduo = observado − previsão. Positivo: subestimação; negativo: superestimação.",
        "Somente meses com valor observado. Não são calculados resíduos futuros.",
        "Prophet: mediana da previsão na validação usada pelo Optuna (não é teste independente).",
        "Diagnóstico da validação; difere de model.residuals() com retreino móvel de um passo.",
        "Gasolina e Etanol em m³. Percentuais sem definição quando real = 0.",
    ]
    for row, nota in enumerate(notas, 1):
        ws.cell(row=row, column=1, value=nota)
    builder.current_row[aba] = len(notas) + 3
    previsoes = []
    for nome in ("Gasolina", "Etanol"):
        pred = predictions_dict[nome]["Prediction"].quantile(0.5)
        mediana = pd.Series(pred.values().flatten(), index=pred.time_index)
        previsoes.append((nome, "Prophet", mediana))

    resumo = []
    for nome, modelo, previsto in previsoes:
        _, val = series_dict[nome].split_before(particao)
        real = pd.Series(val.values().flatten(), index=val.time_index)
        mensal = tabela_residuos(real, previsto)
        if len(mensal) != len(val):
            raise ValueError(f"Validação incompleta na análise de {nome} / {modelo}.")
        for frequencia, tabela in (("Mensal", mensal),):
            titulo = f"{nome} - {modelo} - {frequencia}"
            slug = f"{nome}_{modelo}_{frequencia}".lower()
            tabela.to_csv(os.path.join(PATH_CSVS, f"residuos_{slug}.csv"), index=False)
            fig = figura_residuos(tabela, titulo)
            try:
                fig.savefig(os.path.join(PATH_PLOTS, f"residuos_{slug}.png"), bbox_inches="tight")
                exibicao = tabela if not tabela.empty else pd.DataFrame({
                    "Situação": ["Sem observações na validação."]
                })
                inicio = builder.current_row[aba]
                builder.add_dataframe_figure_pair(
                    aba, exibicao, fig, title=titulo,
                    image_col_offset=8, row_gap=4
                )
                # Reserva espaço para a imagem mesmo em tabelas curtas.
                builder.current_row[aba] = max(builder.current_row[aba], inicio + 52)
            finally:
                plt.close(fig)
            erro = tabela["Resíduo"]
            resumo.append({
                "Série": nome, "Modelo": modelo, "Frequência": frequencia,
                "N": len(tabela),
                "Viés Médio": erro.mean() if len(erro) else None,
                "MAE": erro.abs().mean() if len(erro) else None,
                "RMSE": float(np.sqrt((erro ** 2).mean())) if len(erro) else None,
                "MAPE (%)": tabela["Resíduo (%)"].abs().mean() if len(erro) else None,
            })
    resumo = pd.DataFrame(resumo)
    resumo.to_csv(os.path.join(PATH_CSVS, "residuos_resumo.csv"), index=False)
    linha = builder.current_row[aba]
    ws.cell(row=linha, column=1, value="Resumo dos resíduos").font = Font(bold=True)
    for r, valores in enumerate(dataframe_to_rows(resumo, index=False, header=True), linha + 1):
        for c, valor in enumerate(valores, 1):
            if isinstance(valor, (float, np.floating)) and not np.isfinite(valor):
                valor = None
            ws.cell(row=r, column=c, value=valor)
    ws.freeze_panes = f"B{len(notas) + 5}"


##############################################################################################
# Leitura

controle = os.path.join(PATH_DATA, "arquivos_processados.txt")

while True:
    # Arquivos já processados
    if os.path.exists(controle):
        with open(controle, "r", encoding="utf-8") as f:
            arquivos_processados = set(
                linha.strip() for linha in f if linha.strip()
            )
    else:
        arquivos_processados = set()

    # Arquivos existentes na pasta
    arquivos_data = {
        arq for arq in os.listdir(PATH_DATA)
        if arq.endswith((".xlsx", ".xls"))
    }

    # Apenas arquivos novos
    novos_arquivos = arquivos_data - arquivos_processados

    if not novos_arquivos:
        print("Nenhum arquivo novo adicionado")
        time.sleep(60)
        continue

    for arquivo in sorted(novos_arquivos):

        excel_file = os.path.join(PATH_DATA, arquivo)

        print(f" -> Lendo dados de: {excel_file}")

        df = pd.read_excel(excel_file, engine="openpyxl")

        with open(controle, "a", encoding="utf-8") as f:
            f.write(f"{arquivo}\n")


    ##############################################################################################
    #  preparação dos dados


    df = (
        pd.read_excel(excel_file, sheet_name="Demanda Ciclo Otto (ANP)", engine="openpyxl")
          .rename(columns={
              "Unnamed: 0": "Data",
              "Demanda Etanol Hidratado (m3)": "Etanol",
              "Demanda Gasolina C (m3)": "Gasolina",
              "Demanda Ciclo Otto (m3 gasolina equivalente)": "Otto"
          })
    )
    df["Data"] = pd.to_datetime(df["Data"])

    otto_series = TimeSeries.from_dataframe(df, time_col="Data", value_cols="Otto", freq="MS")
    gasolina_series = TimeSeries.from_dataframe(df, time_col="Data", value_cols="Gasolina", freq="MS")
    etanol_series = TimeSeries.from_dataframe(df, time_col="Data", value_cols="Etanol", freq="MS")

    series_dict = {
        "Otto": otto_series,
        "Gasolina": gasolina_series,
        "Etanol": etanol_series,
    }

    ##############################################################################################
    # Treino Prophet com Optuna para as 3 series 
    
    def objective_prophet(trial, train, val):
        global model

        add_seasonalities = {
            "name": "Arick",
            "seasonal_periods": trial.suggest_int("seasonal_periods", 100, 120),
            "fourier_order": trial.suggest_int("fourier_order", 1, 10),
            "mode": trial.suggest_categorical("mode", ["additive", "multiplicative"]),
        }
        country_holidays = trial.suggest_categorical("country_holiday", ["BR", None])

        #changepoint_prior_scale=trial.suggest_float("changepoint_prior_scale",0.076,0.12,log=True)
        changepoint_prior_scale=trial.suggest_float("changepoint_prior_scale",0.04,0.08,log=True) 
        # changepoint_prior_scale=trial.suggest_float("changepoint_prior_scale",0.07,0.11,log=True); # não mudou
        # changepoint_prior_scale=trial.suggest_float("changepoint_prior_scale",0.15, 0.8,log=True) # intervalo negativo

        model = Prophet(
            add_seasonalities=add_seasonalities,
            changepoint_prior_scale=changepoint_prior_scale,
            country_holidays=country_holidays,
            growth="linear",
        )
        model.fit(train)
        return mape(val, model.predict(len(val)))

    def objective_gas(trial, train, val):
        global model

        add_seasonalities = {
            "name": "Arick",
            "seasonal_periods": trial.suggest_int("seasonal_periods", 100, 120),
            "fourier_order": trial.suggest_int("fourier_order", 1, 10),
            "mode": trial.suggest_categorical("mode", ["additive", "multiplicative"]),
        }
        country_holidays = trial.suggest_categorical("country_holiday", ["BR", None])

        changepoint_prior_scale=trial.suggest_float("changepoint_prior_scale",0.15, 0.8,log=True) # mais alto mas c/ intervalo negativo 

        model = Prophet(
            add_seasonalities=add_seasonalities,
            changepoint_prior_scale=changepoint_prior_scale,
            country_holidays=country_holidays,
            growth="linear",
        )
        model.fit(train)
        return mape(val, model.predict(len(val)))

    def objective_etanol(trial, train, val):
        global model

        add_seasonalities = {
            "name": "Arick",
            "seasonal_periods": trial.suggest_int("seasonal_periods", 100, 120),
            "fourier_order": trial.suggest_int("fourier_order", 1, 10),
            "mode": trial.suggest_categorical("mode", ["additive", "multiplicative"]),
        }
        country_holidays = trial.suggest_categorical("country_holiday", ["BR", None])

        model = Prophet(
            add_seasonalities=add_seasonalities,
            country_holidays=country_holidays,
            growth="linear",
        )
        model.fit(train)
        return mape(val, model.predict(len(val)))


    def callback(study, trial):
        global best_model
        if study.best_trial == trial:
            best_model = model


    best_models_dict = {}

    import sys
    import select
    import time

    def selecionar_particao_com_timeout(timeout=20):
        print("\n--- Seleção de Partição das previsões do Prophet ---")
        print("Opções: [1] 0.80 | [2] 0.85")
        print(f"Você tem {timeout} segundos para escolher. Caso contrário, usaremos a partição com menor MAPE.")
        print("Digite o número da opção e pressione Enter: ", end="", flush=True)

        # Monitora o stdin (teclado)
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)

        if rlist:
            escolha = sys.stdin.readline().strip()
            if escolha == "2":
                return 0.85
            else:
                return 0.80
        else:
            print("\n\n Proxima etapa.. ")
            return 0.80

    particao = selecionar_particao_com_timeout(timeout=20)

    objective_dict = {
        "Otto": objective_prophet,
        "Gasolina": objective_gas,
        "Etanol": objective_etanol,
    }

    for name, serie in series_dict.items():
        print(f"Otimizando hiperparâmetros com Optuna para: {name} (Aguarde...)...")
        train, val = serie.split_before(particao)
        study = optuna.create_study(direction="minimize")
        objective_fn = objective_dict[name]
        study.optimize(
            lambda trial: objective_fn(trial, train, val),
            n_trials=250,
            callbacks=[callback]
        )
        best_models_dict[name] = best_model


    ultimo_mes = serie.end_time().month
    meses_faltantes = 12 - ultimo_mes
    
    horizonte_futuro = 120 + meses_faltantes

    predictions_dict = {}
    for name, best_model in best_models_dict.items():
        serie = series_dict[name]
        train, val = serie.split_before(particao)
        pred = best_model.predict(len(val) + horizonte_futuro, num_samples=100)
        predictions_dict[name] = {"Prediction": pred}

    ##############################################################################################
    # Funções auxiliares para gráficos anuais

    def serie_anual_hist(ts):
        return ts.to_dataframe().set_axis(["Valor"], axis=1).resample("YE").sum()


    def previsao_anual(ts):
        dfp = ts.to_dataframe()
        dfp["Valor"] = dfp.quantile(0.5, axis=1)
        dfp["p05"] = dfp.quantile(.05, axis=1)
        dfp["p95"] = dfp.quantile(.95, axis=1)
        return dfp[["Valor"]].resample("YE").sum(), dfp[["p05", "p95"]].resample("YE").sum()


    def mape_anual(hist, pred):
        idx = hist.index.intersection(pred.index)
        return 100 * mean_absolute_percentage_error(hist.loc[idx, "Valor"], pred.loc[idx, "Valor"])

    ##############################################################################################
    # Gasolina - Prophet

    print("Processando: Gasolina - Prophet...")
    serie = series_dict["Gasolina"]
    pred = predictions_dict["Gasolina"]["Prediction"]

    _, val = serie.split_before(particao)
    erro_gas = mape(val, pred[:len(val)])

    # Plot 1: Mensal
    plt.figure(figsize=(18, 6))
    serie.plot(label="Série Original", color="royalblue")
    pred.plot(label="Forecast (Gasolina)", color="tomato")
    plt.plot([], [], " ", label=f"MAPE: {erro_gas:.2f}%")
    plt.title("Gasolina - Previsão Mensal (Prophet)")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.savefig(os.path.join(PATH_PLOTS, "gasolina_prophet_mensal.png"), bbox_inches="tight")
    plt.close()

    # Salvar Dataframe Plot 1
    datas = pred.time_index

    # Estatísticas das 100 amostras
    df_gas_mensal = pd.DataFrame({
        "Data": datas,
        "Limite Inferior": pred.quantile(0.05).values().flatten(),
        "Mediana": pred.quantile(0.5).values().flatten(),
        "Limite Superior": pred.quantile(0.95).values().flatten()
    })

    df_gas_mensal.to_csv(
        os.path.join(PATH_CSVS, "gasolina_prophet_mensal.csv"),
        index=False
    )

     # Histórico mensal observado
    real = pd.Series(
        serie.univariate_values(),
        index=serie.time_index,
        name="Valor",
    )
    
    # Uma coluna por amostra da previsão
    amostras = pd.DataFrame(
        pred.all_values()[:, 0, :],
        index=pred.time_index,
    )
    
    # Completar o primeiro ano com os meses observados
    # anteriores ao início da previsão.
    inicio = amostras.index.min()
    prefixo = real.loc[
        (real.index.year == inicio.year)
        & (real.index < inicio)
    ]
    
    prefixo_amostras = pd.DataFrame(
        np.repeat(
            prefixo.to_numpy()[:, None],
            amostras.shape[1],
            axis=1,
        ),
        index=prefixo.index,
        columns=amostras.columns,
    )
    
    mensal_completo = pd.concat(
        [prefixo_amostras, amostras]
    ).sort_index()
    
    # Só considerar anos com 12 meses válidos em todas as amostras
    contagem = mensal_completo.resample("YE").count()
    somas = mensal_completo.resample("YE").sum(min_count=12)
    somas = somas.loc[contagem.eq(12).all(axis=1)]
    
    pred_anual = pd.DataFrame({
        "Valor": somas.quantile(0.50, axis=1),
    })
    int_anual = pd.DataFrame({
        "p05": somas.quantile(0.05, axis=1),
        "p95": somas.quantile(0.95, axis=1),
    })
    
    # Histórico anual: somente anos completos, sem valores previstos
    hist_anual = real.resample("YE").sum(min_count=12).to_frame()
    hist_anual = hist_anual.loc[
        real.resample("YE").count().eq(12)
    ]
    
    # Avaliação: somente anos com 12 meses previstos na validação.
    # Exclui o primeiro ano se ele foi completado com dados de treino.
    n_previstos = amostras.resample("YE").count()
    anos_avaliaveis = n_previstos.index[
        n_previstos.eq(12).all(axis=1)
    ]
    idx = hist_anual.index.intersection(
        pred_anual.index
    ).intersection(anos_avaliaveis)
    
    erro_gas_anual = (
        mape_anual(hist_anual.loc[idx], pred_anual.loc[idx])
        if len(idx) else np.nan
    )

    plt.figure(figsize=(18, 6))
    plt.plot(hist_anual.index, hist_anual["Valor"], label="Histórico Anual", color="royalblue")
    plt.plot(pred_anual.index, pred_anual["Valor"], label="Forecast Anual", color="tomato")
    plt.fill_between(int_anual.index, int_anual["p05"], int_anual["p95"], color="tomato", alpha=.2, label="Intervalo de Previsão")
    plt.plot([], [], " ", label=f"MAPE Anual: {erro_gas_anual:.2f}%")
    plt.title("Gasolina - Previsão Anual")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.savefig(os.path.join(PATH_PLOTS, "gasolina_prophet_anual.png"), bbox_inches="tight")
    plt.close()

    # Salvar Dataframe Plot 2 (Anual)
    df_gas_anual = pd.DataFrame({
        "Data": pred_anual.index,
        "Limite Inferior": int_anual["p05"].values,
        "Mediana": pred_anual["Valor"].values,
        "Limite Superior": int_anual["p95"].values
    })

    df_gas_anual.to_csv(
        os.path.join(PATH_CSVS, "gasolina_prophet_anual.csv"),
        index=False
    )


    # TimesFM
    
    print("Processando: Gasolina - TimesFM...")
    df_gas = (
        pd.read_excel(excel_file, sheet_name="Demanda Ciclo Otto (ANP)", engine="openpyxl")
          .rename(columns={
              "Unnamed: 0": "Data",
              "Demanda Etanol Hidratado (m3)": "Etanol",
              "Demanda Gasolina C (m3)": "Gasolina",
              "Demanda Ciclo Otto (m3 gasolina equivalente)": "Otto"
          })
          .drop(["Otto", "Etanol"], axis=1)
    )
    df_gas.columns = ["ds", "y"]
    df_gas["unique_id"] = "BR"
    df_gas["ds"] = pd.to_datetime(df_gas["ds"])


    # Inicializar modelo TimesFM 3.0 a partir dos pesos LOCAIS (offline).
    ultimo_mes = df_gas["ds"].max().month
    meses_faltantes = 12 - ultimo_mes
    tam_horizonte = 120 + meses_faltantes

    forecaster = TimesFM3Forecaster.from_pretrained(
        MODEL_PATH_FOUNDATION,
        per_core_batch_size=4,
        local_files_only=True,
    )

    def prever_timesfm(df_serie, horizonte):
        torch_out = forecaster.predict(
            context=df_serie["y"].values.astype(np.float32),
            horizon=horizonte,
            return_quantiles=True,
        )
        if isinstance(torch_out.forecast, pd.DataFrame):
            forecast_values = torch_out.forecast.copy().reset_index(drop=True)
        else:
            forecast_values = pd.DataFrame({
                "timesfm": np.array(torch_out.forecast).flatten()
            })

        q_array = getattr(torch_out, "quantiles", None)
        if q_array is not None:
            q_array = np.array(q_array)
            if q_array.ndim == 3:
                q_array = q_array[0]
        for coluna, indice in [("timesfm-q-0.1", 0), ("timesfm-q-0.9", -1)]:
            if coluna not in forecast_values.columns:
                forecast_values[coluna] = (
                    q_array[:, indice]
                    if q_array is not None and q_array.shape[-1] >= 9
                    else forecast_values["timesfm"]
                )

        forecast_values["ds"] = pd.date_range(
            start=pd.to_datetime(df_serie["ds"].iloc[-1]) + pd.DateOffset(months=1),
            periods=horizonte,
            freq="MS",
        )
        forecast_values["unique_id"] = df_serie["unique_id"].iloc[0]
        return forecast_values
    
    forecast_df = prever_timesfm(df_gas, tam_horizonte)


    # Usando reset_index() para evitar ambiguidade do "ds" no merge
    df_gas_anual_FM = df_gas.drop(columns=["unique_id"]).set_index("ds").resample("YE").sum().reset_index()

    serie_df = forecast_df.copy()
    serie_df["ds"] = pd.to_datetime(serie_df["ds"])
    serie_df_anual = serie_df.drop(columns=["unique_id"]).set_index("ds").resample("YE").sum().reset_index()

    # Corrigir o ano de transição (no caso em que esse codigo foi escrito: 2026)
    ultimo_ano_hist = df_gas["ds"].dt.year.max()
    primeiro_ano_forecast = forecast_df["ds"].dt.year.min()
    if ultimo_ano_hist == primeiro_ano_forecast:
        ano_transicao = ultimo_ano_hist
        # Histórico do ano de transição
        hist_parcial = df_gas[
            df_gas["ds"].dt.year == ano_transicao
        ].copy()
        # Forecast do mesmo ano
        forecast_parcial = forecast_df[
            forecast_df["ds"].dt.year == ano_transicao
        ].copy()
        # Soma anual completa
        valor_anual = (
            hist_parcial["y"].sum()
            + forecast_parcial["timesfm"].sum()
        )
        p10_anual = forecast_parcial["timesfm-q-0.1"].sum()
        p90_anual = forecast_parcial["timesfm-q-0.9"].sum()
        data_ano = pd.Timestamp(f"{ano_transicao}-12-31")
    
        # Atualiza último registro do histórico anual
        mask_hist = df_gas_anual_FM["ds"] == data_ano
        if mask_hist.any():
            df_gas_anual_FM.loc[mask_hist, "y"] = valor_anual
    
        # Atualiza primeiro registro da previsão anual
        mask_prev = serie_df_anual["ds"] == data_ano
        if mask_prev.any():
            serie_df_anual.loc[mask_prev, "timesfm"] = valor_anual
            serie_df_anual.loc[mask_prev, "timesfm-q-0.1"] = p10_anual
            serie_df_anual.loc[mask_prev, "timesfm-q-0.9"] = p90_anual

    # Remover intervalo do primeiro ano previsto (pois o historico não tem intervalo para compeltar
    serie_df_anual.loc[
        serie_df_anual.index[0],
        ["timesfm-q-0.1", "timesfm-q-0.9"]
    ] = np.nan

    # Plot 3
    plt.figure(figsize=(15, 5))
    plt.title("Gasolina - Previsão Anual (TimesFM)")
    plt.plot(df_gas_anual_FM["ds"], df_gas_anual_FM["y"], label="Série Original", color="royalblue")
    plt.plot(serie_df_anual["ds"], serie_df_anual["timesfm"], label="Previsão TimesFM", color="orange")
    plt.fill_between(
        serie_df_anual["ds"],
        serie_df_anual["timesfm-q-0.1"],
        serie_df_anual["timesfm-q-0.9"],
        label="Intervalo de Previsão 80%",
        color="orange",
        alpha=0.3,
    )
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.grid(linestyle="--", color="grey", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PATH_PLOTS, "gasolina_timesfm_anual.png"), bbox_inches="tight")
    plt.close()


    # Salvar Dataframe Plot 3 (Anual)
    df_gas_timesfm_save = (
        serie_df_anual[
            ["ds", "timesfm-q-0.1", "timesfm", "timesfm-q-0.9"]
        ]
        .rename(columns={
            "ds": "Data",
            "timesfm-q-0.1": "Limite Inferior",
            "timesfm": "Mediana",
            "timesfm-q-0.9": "Limite Superior",
        })
    )

    df_gas_timesfm_save.to_csv(
        os.path.join(PATH_CSVS, "gasolina_timesfm_anual.csv"),
        index=False
    )

    # Etanol - Prophet
    print("Processando: Etanol - Prophet...")
    serie = series_dict["Etanol"]
    pred = predictions_dict["Etanol"]["Prediction"]

    _, val = serie.split_before(particao)
    erro_etanol = mape(val, pred[:len(val)])

    # Plot 4
    plt.figure(figsize=(18, 6))
    serie.plot(label="Série Original", color="royalblue")
    pred.plot(label="Forecast (Etanol)", color="tomato")
    plt.plot([], [], " ", label=f"MAPE: {erro_etanol:.2f}%")
    plt.title("Etanol - Previsão Mensal (Prophet)")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.savefig(os.path.join(PATH_PLOTS, "etanol_prophet_mensal.png"), bbox_inches="tight")
    plt.close()

    # Salvar Dataframe Plot 4
    datas = pred.time_index

    # Estatísticas das 100 amostras
    df_etanol_mensal = pd.DataFrame({
        "Data": datas,
        "Limite Inferior": pred.quantile(0.05).values().flatten(),
        "Mediana": pred.quantile(0.5).values().flatten(),
        "Limite Superior": pred.quantile(0.95).values().flatten()
    })

    df_etanol_mensal.to_csv(
        os.path.join(PATH_CSVS, "etanol_prophet_mensal.csv"),
        index=False
    )


    # Plot 5
    hist_anual = serie_anual_hist(serie)
    pred_anual, int_anual = previsao_anual(pred)
    erro_anual = mape_anual(hist_anual, pred_anual)

    ## corrigir ultimo ano
    serie_fim = serie.end_time()
    pred_futuro = pred.drop_before(serie_fim)
    df_hist = serie.to_dataframe()
    df_pred = pred.quantile(0.5).to_dataframe()
    df_pred = df_pred[df_pred.index > df_hist.index.max()]
    ano_transicao = df_hist.index.max().year
    hist_ano = df_hist[df_hist.index.year == ano_transicao]
    pred_ano = df_pred[df_pred.index.year == ano_transicao]
    valor_completo = (
        hist_ano.iloc[:, 0].sum()
        + pred_ano.iloc[:, 0].sum()
    )
    hist_anual.loc[
        pd.Timestamp(f"{ano_transicao}-12-31"),
        "Valor"
    ] = valor_completo

    erro_anual = mape_anual(hist_anual, pred_anual)


    plt.figure(figsize=(18, 6))
    plt.plot(hist_anual.index, hist_anual["Valor"], label="Histórico Anual", color="royalblue")
    plt.plot(pred_anual.index, pred_anual["Valor"], label="Forecast Anual", color="tomato")
    plt.fill_between(int_anual.index, int_anual["p05"], int_anual["p95"], color="tomato", alpha=.2, label="Intervalo de Previsão")
    plt.plot([], [], " ", label=f"MAPE Anual: {erro_anual:.2f}%")
    plt.title("Etanol - Previsão Anual")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.savefig(os.path.join(PATH_PLOTS, "etanol_prophet_anual.png"), bbox_inches="tight")
    plt.close()

    # Salvar Dataframe Plot 5 (Anual)
    df_etanol_anual_save = pd.DataFrame({
        "Data": pred_anual.index,
        "Limite Inferior": int_anual["p05"].values,
        "Mediana": pred_anual["Valor"].values,
        "Limite Superior": int_anual["p95"].values
    })

    df_etanol_anual_save.to_csv(
        os.path.join(PATH_CSVS, "etanol_prophet_anual.csv"),
        index=False
    )

    # # Salvar Dataframe Plot 5
    # df_etanol_anual_save = hist_anual.join(pred_anual, lsuffix='_historico', rsuffix='_forecast').join(int_anual)
    # df_etanol_anual_save.to_csv(os.path.join(PATH_CSVS, "etanol_prophet_anual.csv"))


    # Etanol - TimesFM
    print("Processando: Etanol - TimesFM...")
    df_eta = (
        pd.read_excel(excel_file, sheet_name="Demanda Ciclo Otto (ANP)", engine="openpyxl")
          .rename(columns={
              "Unnamed: 0": "Data",
              "Demanda Etanol Hidratado (m3)": "Etanol",
              "Demanda Gasolina C (m3)": "Gasolina",
              "Demanda Ciclo Otto (m3 gasolina equivalente)": "Otto"
          })
          .drop(["Otto", "Gasolina"], axis=1)
    )
    df_eta.columns = ["ds", "y"]
    df_eta["unique_id"] = "BR"
    df_eta["ds"] = pd.to_datetime(df_eta["ds"])

    forecast_df = prever_timesfm(df_eta, tam_horizonte)

    # Usando reset_index() para evitar ambiguidade do "ds" no merge
    df_eta_anual = df_eta.drop(columns=["unique_id"]).set_index("ds").resample("YE").sum().reset_index()

    serie_df = forecast_df.copy()
    serie_df["ds"] = pd.to_datetime(serie_df["ds"])
    serie_df_anual = serie_df.drop(columns=["unique_id"]).set_index("ds").resample("YE").sum().reset_index()


        # Corrigir o ano de transição (no caso em que esse codigo foi escrito: 2026)
    ultimo_ano_hist = df_eta["ds"].dt.year.max()
    primeiro_ano_forecast = forecast_df["ds"].dt.year.min()
    if ultimo_ano_hist == primeiro_ano_forecast:
        ano_transicao = ultimo_ano_hist
        # Histórico do ano de transição
        hist_parcial = df_eta[
            df_eta["ds"].dt.year == ano_transicao
        ].copy()
        # Forecast do mesmo ano
        forecast_parcial = forecast_df[
            forecast_df["ds"].dt.year == ano_transicao
        ].copy()
        # Soma anual completa
        valor_anual = (
            hist_parcial["y"].sum()
            + forecast_parcial["timesfm"].sum()
        )
        p10_anual = forecast_parcial["timesfm-q-0.1"].sum()
        p90_anual = forecast_parcial["timesfm-q-0.9"].sum()
        data_ano = pd.Timestamp(f"{ano_transicao}-12-31")
    
        # Atualiza último registro do histórico anual
        mask_hist = df_eta_anual["ds"] == data_ano
        if mask_hist.any():
            df_eta_anual.loc[mask_hist, "y"] = valor_anual
    
        # Atualiza primeiro registro da previsão anual
        mask_prev = serie_df_anual["ds"] == data_ano
        if mask_prev.any():
            serie_df_anual.loc[mask_prev, "timesfm"] = valor_anual
            serie_df_anual.loc[mask_prev, "timesfm-q-0.1"] = p10_anual
            serie_df_anual.loc[mask_prev, "timesfm-q-0.9"] = p90_anual

    # Remover intervalo do primeiro ano previsto (pois o historico não tem intervalo para compeltar
    serie_df_anual.loc[
        serie_df_anual.index[0],
        ["timesfm-q-0.1", "timesfm-q-0.9"]
    ] = np.nan

    # Plot 6
    plt.figure(figsize=(15, 5))
    plt.title("Etanol - Previsão Anual (TimesFM)")
    plt.plot(df_eta_anual["ds"], df_eta_anual["y"], label="Série Original", color="royalblue")
    plt.plot(serie_df_anual["ds"], serie_df_anual["timesfm"], label="Previsão TimesFM", color="orange")
    plt.fill_between(
        serie_df_anual["ds"],
        serie_df_anual["timesfm-q-0.1"],
        serie_df_anual["timesfm-q-0.9"],
        label="Intervalo de Previsão 80%",
        color="orange",
        alpha=0.3,
    )
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.grid(linestyle="--", color="grey", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PATH_PLOTS, "etanol_timesfm_anual.png"), bbox_inches="tight")
    plt.close()

    # Salvar Dataframe Plot 6 (Anual)
    df_etanol_timesfm_save = (
        serie_df_anual[
            ["ds", "timesfm-q-0.1", "timesfm", "timesfm-q-0.9"]
        ]
        .rename(columns={
            "ds": "Data",
            "timesfm-q-0.1": "Limite Inferior",
            "timesfm": "Mediana",
            "timesfm-q-0.9": "Limite Superior",
        })
    )

    df_etanol_timesfm_save.to_csv(
        os.path.join(PATH_CSVS, "etanol_timesfm_anual.csv"),
        index=False
    )

    # Etanol reconstruído a partir de Otto e Gasolina
    print("Processando: Etanol Reconstruído...")
    serie = series_dict["Etanol"]

    ### diminuindo intervalo da gasolina
    gas_min = predictions_dict["Gasolina"]["Prediction"].quantile(0.05)
    gas_med = predictions_dict["Gasolina"]["Prediction"].quantile(0.50)
    gas_max = predictions_dict["Gasolina"]["Prediction"].quantile(0.95)
    
    gas_min_reduzido = gas_med - ((gas_med - gas_min) * 0.9)
    gas_max_reduzido = gas_med + ((gas_max - gas_med) * 0.7)
    
    pred = (predictions_dict["Otto"]["Prediction"] - predictions_dict["Gasolina"]["Prediction"]) / 0.7
    pred_max = (predictions_dict["Otto"]["Prediction"].quantile(0.95) 
                - gas_max_reduzido) / 0.7
    pred_min = (predictions_dict["Otto"]["Prediction"].quantile(0.05) 
                - gas_min_reduzido) / 0.7
    pred_med = (predictions_dict["Otto"]["Prediction"].quantile(0.5) 
                - predictions_dict["Gasolina"]["Prediction"].quantile(0.5)) / 0.7


    _, val = serie.split_before(particao)

    # Plot 7
    plt.figure(figsize=(15, 5))
    serie.plot(label="Série Etanol", color="royalblue")
    pred_med.plot(label="Previsão Etanol Reconstruído", color="seagreen")
    plt.fill_between(pred.time_index,pred_min.values().flatten(),pred_max.values().flatten(),
                     color="seagreen",alpha=0.2,
    label="Intervalo de Previsão")  
    plt.plot([], [], " ", label=f"MAPE: {mape(val, pred):.2f}%")
    plt.title("Etanol Reconstruído - Previsão Mensal")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.savefig(os.path.join(PATH_PLOTS, "etanol_reconstruido_mensal.png"), bbox_inches="tight")
    plt.close()

    # Salvar Dataframe Plot 7

    df_etanol_recon_mensal = pd.DataFrame({
        "Data": pred.time_index,
        "Limite Inferior": pred_min.values().flatten(),
        "Mediana": pred_med.values().flatten(),
        "Limite Superior": pred_max.values().flatten()
    })

    df_etanol_recon_mensal.to_csv(
        os.path.join(PATH_CSVS, "etanol_reconstruido_mensal.csv"),
        index=False
    )
    
    pred_med_anual = (
        pred_med.to_dataframe()
        .set_axis(["Valor"], axis=1)
        .resample("YE")
        .sum()
    )
    
    pred_min_anual = (
        pred_min.to_dataframe()
        .set_axis(["Valor"], axis=1)
        .resample("YE")
        .sum()
    )
    
    pred_max_anual = (
        pred_max.to_dataframe()
        .set_axis(["Valor"], axis=1)
        .resample("YE")
        .sum()
    )
    
    erro_final_mape_anual = mape_anual(hist_anual, pred_med_anual)
    
    plt.figure(figsize=(18, 6))
    
    plt.plot(hist_anual.index, hist_anual["Valor"], label="Histórico Anual", color="royalblue")
    
    plt.plot(
        pred_med_anual.index,
        pred_med_anual["Valor"],
        label="Forecast Reconstruído",
        color="seagreen"
    )
    
    plt.fill_between(
        pred_med_anual.index,
        pred_min_anual["Valor"],
        pred_max_anual["Valor"],
        color="seagreen",
        alpha=0.2,
        label="Intervalo de Previsão"
    )
    
    plt.plot([], [], " ",
             label=f"MAPE Anual: {erro_final_mape_anual:.2f}%")
    
    plt.title("Etanol Reconstruído - Previsão Anual")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    
    plt.savefig(
        os.path.join(PATH_PLOTS, "etanol_reconstruido_anual.png"),
        bbox_inches="tight"
    )
    
    plt.close()

    df_etanol_recon_anual = pd.DataFrame({
        "Data": pred_med_anual.index,
        "Limite Inferior": pred_min_anual["Valor"].values,
        "Mediana": pred_med_anual["Valor"].values,
        "Limite Superior": pred_max_anual["Valor"].values
    })
    
    df_etanol_recon_anual.to_csv(
        os.path.join(PATH_CSVS, "etanol_reconstruido_anual.csv"),
        index=False
    )

    # Etanol reconstruído com reconciliação hierárquica MinT (WLS_VAR)
    print("Processando: Etanol Reconstruído (MinT)...")
    names_mint = ["Otto", "Gasolina", "Etanol"]
    HIER = {"Gasolina": ["Otto"], "Etanol": ["Otto"]}

    df_hier = pd.concat(
        [
            pd.Series(
                series_dict[name].all_values()[:, 0, 0],
                index=series_dict[name].time_index,
                name=name,
            )
            for name in names_mint
        ],
        axis=1,
    ).dropna()

    df_hier["Etanol"] *= 0.7

    assert np.allclose(
        df_hier["Otto"], df_hier["Gasolina"] + df_hier["Etanol"], atol=1e-6, rtol=0
    ), "Histórico não coerente"

    residuos_dict = {}
    for name in names_mint:
        train_ind, _ = series_dict[name].split_before(particao)
        model_bt = best_models_dict[name].untrained_model()
        yhat = model_bt.historical_forecasts(
            series=train_ind,
            start=0.60,
            forecast_horizon=1,
            stride=1,
            retrain=True,
            last_points_only=True,
            num_samples=1,
            verbose=False,
        )
        real_bt = pd.Series(train_ind.all_values()[:, 0, 0], index=train_ind.time_index)
        previsto_bt = pd.Series(yhat.all_values()[:, 0, 0], index=yhat.time_index)
        residuos_dict[name] = real_bt - previsto_bt

    resid_df = pd.DataFrame(residuos_dict)[names_mint].dropna()
    resid_df["Etanol"] *= 0.7
    residuos_hier = TimeSeries.from_dataframe(resid_df).with_hierarchy(HIER)

    datas_mint = predictions_dict["Otto"]["Prediction"].time_index
    for name in names_mint:
        assert predictions_dict[name]["Prediction"].time_index.equals(datas_mint)

    pred_values_hier = np.concatenate(
        [predictions_dict[name]["Prediction"].all_values() for name in names_mint],
        axis=1,
    )
    pred_values_hier[:, 2, :] *= 0.7

    previsoes_base = TimeSeries.from_times_and_values(
        datas_mint, pred_values_hier, columns=names_mint
    ).with_hierarchy(HIER)

    rec_mint = MinTReconciliator(method="wls_var")
    rec_mint.fit(residuos_hier)
    previsao_coerente = rec_mint.transform(previsoes_base)

    values_coh = previsao_coerente.all_values()
    assert np.allclose(values_coh[:, 0, :], values_coh[:, 1, :] + values_coh[:, 2, :])

    for name in names_mint:
        predictions_dict[name]["Reconciled"] = previsao_coerente[name]
    predictions_dict["Etanol"]["Reconciled"] = previsao_coerente["Etanol"] / 0.7

    serie_mint = series_dict["Etanol"]
    pred_mint = predictions_dict["Etanol"]["Reconciled"]
    _, val_mint = serie_mint.split_before(particao)

    erro_mint_mensal = mape(val_mint, pred_mint.quantile(0.5)[:len(val_mint)])

    # Plot 8a: Etanol Reconstruído (MinT) - Mensal
    plt.figure(figsize=(15, 5))
    serie_mint.plot(label="Série Original", color="royalblue")
    pred_mint.plot(
        label=f"MinT WLS_VAR | MAPE: {erro_mint_mensal:.2f}%",
        color="purple",
        low_quantile=0.05,
        high_quantile=0.95,
    )
    plt.axvline(val_mint.start_time(), linestyle="--", color="gray", label="Início da validação")
    plt.title("Etanol Reconstruído (MinT) - Previsão Mensal (Prophet + MinT WLS_VAR)")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.savefig(os.path.join(PATH_PLOTS, "etanol_reconstruido_mint_mensal.png"), bbox_inches="tight")
    plt.close()

    df_etanol_mint_mensal = pd.DataFrame({
        "Data": pred_mint.time_index,
        "Limite Inferior": pred_mint.quantile(0.05).values().flatten(),
        "Mediana": pred_mint.quantile(0.5).values().flatten(),
        "Limite Superior": pred_mint.quantile(0.95).values().flatten(),
    })

    df_etanol_mint_mensal.to_csv(
        os.path.join(PATH_CSVS, "etanol_reconstruido_mint_mensal.csv"),
        index=False
    )

    def previsao_anual_samples(serie_ts):
        df_s = pd.DataFrame(serie_ts.all_values()[:, 0, :], index=serie_ts.time_index)
        anual_s = df_s.resample("YE").sum()
        contagem_s = df_s.resample("YE").count().iloc[:, 0]
        anual_s = anual_s.loc[contagem_s == 12]
        central_s = pd.DataFrame({"Valor": anual_s.median(axis=1)})
        intervalo_s = pd.DataFrame({
            "p05": anual_s.quantile(0.05, axis=1),
            "p95": anual_s.quantile(0.95, axis=1),
        })
        return central_s, intervalo_s

    def calcular_mape_anual_mint(real_a, previsto_a):
        datas_a = real_a.index.intersection(previsto_a.index)
        if len(datas_a) == 0:
            return np.nan
        y_a = real_a.loc[datas_a, "Valor"].values
        yhat_a = previsto_a.loc[datas_a, "Valor"].values
        return 100 * np.mean(np.abs((y_a - yhat_a) / y_a))

    def completar_ano_transicao_mint(serie_orig, pred_ts):
        df_hist = pd.DataFrame(serie_orig.all_values()[:, 0, :], index=serie_orig.time_index)
        df_pred = pd.DataFrame(pred_ts.all_values()[:, 0, :], index=pred_ts.time_index)
        df_pred = df_pred.loc[df_pred.index > serie_orig.end_time()]
        df_hist = pd.DataFrame(
            np.repeat(df_hist.values, pred_ts.n_samples, axis=1),
            index=df_hist.index,
        )
        combinado = pd.concat([df_hist, df_pred]).sort_index()
        ts_combinado = TimeSeries.from_times_and_values(
            combinado.index, combinado.values[:, None, :]
        )
        return previsao_anual_samples(ts_combinado)

    hist_anual_mint, _ = previsao_anual_samples(serie_mint)
    val_anual_mint, _ = previsao_anual_samples(val_mint)
    mint_anual, int_mint = previsao_anual_samples(pred_mint)
    erro_mint_anual = calcular_mape_anual_mint(val_anual_mint, mint_anual)

    ano_inicio_mint = serie_mint.end_time().year + int(serie_mint.end_time().month == 12)
    mint_completo, int_mint_completo = completar_ano_transicao_mint(serie_mint, pred_mint)

    def combinar_anual_mint(validacao_a, futuro_a):
        return pd.concat([
            validacao_a[validacao_a.index.year < ano_inicio_mint],
            futuro_a[futuro_a.index.year >= ano_inicio_mint],
        ]).sort_index()

    mint_anual_plot = combinar_anual_mint(mint_anual, mint_completo)
    int_mint_plot = combinar_anual_mint(int_mint, int_mint_completo)

    # Plot 8b: Etanol Reconstruído (MinT) - Anual
    plt.figure(figsize=(18, 6))
    plt.plot(hist_anual_mint.index, hist_anual_mint["Valor"], label="Histórico Anual", color="royalblue")
    plt.plot(
        mint_anual_plot.index,
        mint_anual_plot["Valor"],
        label=f"MinT WLS_VAR | MAPE Anual: {erro_mint_anual:.2f}%",
        color="purple",
    )
    plt.fill_between(
        int_mint_plot.index,
        int_mint_plot["p05"],
        int_mint_plot["p95"],
        color="purple",
        alpha=0.2,
        label="Intervalo MinT (90%)",
    )
    plt.title("Etanol Reconstruído (MinT) - Previsão Anual (Prophet + MinT WLS_VAR)")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.savefig(os.path.join(PATH_PLOTS, "etanol_reconstruido_mint_anual.png"), bbox_inches="tight")
    plt.close()

    df_etanol_mint_anual = pd.DataFrame({
        "Data": mint_anual_plot.index,
        "Limite Inferior": int_mint_plot["p05"].values,
        "Mediana": mint_anual_plot["Valor"].values,
        "Limite Superior": int_mint_plot["p95"].values,
    })

    df_etanol_mint_anual.to_csv(
        os.path.join(PATH_CSVS, "etanol_reconstruido_mint_anual.csv"),
        index=False
    )

    # Comparação final: Prophet x Reconstruído x Reconstruído (MinT)
    print("Processando: Comparação Final (Prophet x Reconstruído x MinT)...")
    serie = series_dict["Etanol"]
    pred_p = predictions_dict["Etanol"]["Prediction"]
    pred_r = (predictions_dict["Otto"]["Prediction"] - predictions_dict["Gasolina"]["Prediction"]) / 0.7
    pred_m = predictions_dict["Etanol"]["Reconciled"]
    _, val = serie.split_before(particao)

    hist_val_anual = (
        val.to_dataframe()
           .set_axis(["Valor"], axis=1)
           .resample("YE")
           .sum()
    )

    # Plot 9
    plt.figure(figsize=(18, 6))
    serie.plot(label="Série Histórica", color="royalblue")
    pred_p.plot(label="Previsão Etanol (Prophet)", color="tomato")
    # pred_r.plot(label="Previsão Reconstruído", color="seagreen")
    pred_med.plot(label="Previsão Etanol Reconstruído", color="seagreen")
    plt.fill_between(pred.time_index,pred_min.values().flatten(),pred_max.values().flatten(),
                     color="seagreen",alpha=0.2)
    pred_m.plot(label="Previsão Etanol Reconstruído (MinT)", color="purple", low_quantile=0.05, high_quantile=0.95)
    plt.plot([], [], " ", label=f"MAPE Etanol (Prophet): {mape(val, pred_p):.2f}%")
    plt.plot([], [], " ", label=f"MAPE Reconstruído: {mape(val, pred):.2f}%")
    plt.plot([], [], " ", label=f"MAPE Reconstruído (MinT): {erro_mint_mensal:.2f}%")
    plt.title("Etanol - Comparação Mensal")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.savefig(os.path.join(PATH_PLOTS, "comparacao_etanol_mensal.png"), bbox_inches="tight")
    plt.close()

    # Salvar Dataframe Plot 9

    real = val.to_dataframe().iloc[:, 0]

    pred_prophet = (
        pred_p.quantile(0.5)
        .to_dataframe()
        .iloc[:, 0]
    )

    pred_recon = (
        pred_r.quantile(0.5)
        .to_dataframe()
        .iloc[:, 0]
    )

    pred_mint_med = (
        pred_m.quantile(0.5)
        .to_dataframe()
        .iloc[:, 0]
    )

    df_comp_mensal = pd.DataFrame(index=pred_prophet.index)

    df_comp_mensal["Valor Real"] = real
    df_comp_mensal["Previsão Etanol"] = pred_prophet
    df_comp_mensal["Previsão Etanol Reconstruido"] = pred_recon
    df_comp_mensal["Previsão Etanol Reconstruido (MinT)"] = pred_mint_med

    df_comp_mensal = (
        df_comp_mensal
        .reset_index()
        .rename(columns={"index": "Data"})
    )

    df_comp_mensal.to_csv(
        os.path.join(PATH_CSVS, "comparacao_etanol_mensal.csv"),
        index=False
    )

    # Plot 10

    def anual(ts):
        df_ = ts.to_dataframe()

        df_["Valor"] = df_.quantile(.5, axis=1)  # mediana
        df_["p05"] = df_.quantile(.05, axis=1)
        df_["p95"] = df_.quantile(.95, axis=1)

        pred = df_[["Valor"]].resample("YE").sum()
        intervalo = df_[["p05", "p95"]].resample("YE").sum()

        idx = hist_anual.index.intersection(pred.index)
        erro = 100 * mean_absolute_percentage_error(
            hist_anual.loc[idx, "Valor"],
            pred.loc[idx, "Valor"]
        )

        return pred, intervalo, erro

    pred_p_a, int_p, mape_p_a = anual(pred_p)
    pred_r_a, int_r, mape_r_a = anual(pred_r)
    pred_m_a, int_m, mape_m_a = anual(pred_m)

    plt.figure(figsize=(18, 6))
    plt.plot(hist_anual.index, hist_anual["Valor"], color="royalblue", lw=2, label="Série Histórica")
    plt.plot(pred_p_a.index, pred_p_a["Valor"], color="tomato", lw=2, label="Previsão Etanol (Prophet)")
    plt.fill_between(int_p.index, int_p["p05"], int_p["p95"], color="tomato", alpha=.15)

    plt.plot(pred_r_a.index, pred_r_a["Valor"], color="seagreen", lw=2, label="Previsão Reconstruído")
    plt.fill_between(int_r.index, int_r["p05"], int_r["p95"], color="seagreen", alpha=.15)

    plt.plot(pred_m_a.index, pred_m_a["Valor"], color="purple", lw=2, label="Previsão Reconstruído (MinT)")
    plt.fill_between(int_m.index, int_m["p05"], int_m["p95"], color="purple", alpha=.15)

    plt.plot([], [], " ", label=f"MAPE Etanol (Prophet): {mape_p_a:.2f}%")
    plt.plot([], [], " ", label=f"MAPE Reconstruído: {mape_r_a:.2f}%")
    plt.plot([], [], " ", label=f"MAPE Reconstruído (MinT): {mape_m_a:.2f}%")

    plt.title("Etanol - Comparação Anual")
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.legend()
    plt.savefig(os.path.join(PATH_PLOTS, "comparacao_etanol_anual.png"), bbox_inches="tight")
    plt.close()


    df_comp_anual = pd.DataFrame(index=pred_p_a.index)

    df_comp_anual["Valor Real"] = hist_val_anual["Valor"]
    df_comp_anual["Previsão Etanol (Prophet)"] = pred_p_a["Valor"]
    df_comp_anual["Previsão Etanol (Reconstruido)"] = pred_r_a["Valor"]
    df_comp_anual["Previsão Etanol Reconstruido (MinT)"] = pred_m_a["Valor"]

    df_comp_anual = (
        df_comp_anual
        .reset_index()
        .rename(columns={"index": "Data"})
    )

    df_comp_anual.to_csv(
        os.path.join(PATH_CSVS, "comparacao_etanol_anual.csv"),
        index=False
    )


    df_list = []

    plt.figure(figsize=(18, 6))

    # Mapa de cores para diferenciar Original vs Previsão de cada variável
    cores_map = {
        'gasolina': {'orig': 'royalblue', 'pred': 'tomato'},
        'otto':     {'orig': 'black', 'pred': 'red'},
        'etanol':   {'orig': 'forestgreen', 'pred': 'darkorange'}
    }

    print(" -> Lendo 'predictions_dict' e gerando plot consolidado...")

    for name, info in predictions_dict.items():
        # Pega a previsão estocástica já calculada
        pred = info["Prediction"]
        serie = series_dict[name]
        
        # Calcula o MAPE dinamicamente usando a particao que o usuário escolheu no timeout
        _, val = serie.split_before(particao)
        mape_pred = round(mape(val, pred[:len(val)]), 2)
        
        # Mapeia a cor correta baseada no nome da variável
        chave = 'gasolina' if 'gas' in name.lower() else ('otto' if 'otto' in name.lower() else 'etanol')
        cores = cores_map.get(chave, {'orig': 'blue', 'pred': 'red'})
        
        # Extrai a mediana (0.5) da previsão para plotar a linha principal e salvar no Excel
        pred_mediana = pred.quantile(0.5)
        pred_p05 = pred.quantile(0.05)
        pred_p95 = pred.quantile(0.95)
        
        # Plotagem seguindo o mesmo estilo visual Darts das anteriores
        serie.plot(
            label=f"Série Original ({name})",
            color=cores['orig'],
            lw=1.5
        )
        
        # Previsão (mediana)
        pred_mediana.plot(
            label=f"Previsão {name} (Optuna - MAPE: {mape_pred}%)",
            color=cores['pred'],
            linestyle='--',
            lw=2
        )
        
        # Intervalo de previsão
        plt.fill_between(
            pred_p05.time_index,
            pred_p05.univariate_values(),
            pred_p95.univariate_values(),
            color=cores['pred'],
            alpha=0.15
        )
        
        # --- Preparação das colunas para a Sheet do Excel ---
        df_orig_pd = serie.to_dataframe().rename(columns={serie.to_dataframe().columns[0]: f"{name}_Original"})
        df_pred_pd = pred_mediana.to_dataframe().rename(columns={pred_mediana.to_dataframe().columns[0]: f"{name}_Previsao"})
        
        # df_list.append(df_orig_pd)
        df_list.append(df_pred_pd)

    # Customizações de estilo idênticas aos seus outros gráficos
    plt.title("Ciclo Otto, Gasolina e Etanol - Previsões (Prophet)", fontsize=14, fontweight='bold')
    plt.xlabel("Data")
    plt.ylabel("Demanda (m³)")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc="upper left")
    plt.tight_layout()

    # Salva a imagem combinada exatamente na pasta de plots
    plot_path = os.path.join(PATH_PLOTS, "original_vs_previsao_optuna.png")
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()

    # Une todos os DataFrames pelo índice temporal e reseta transformando a Data em coluna pura
    df_original_previsao = pd.concat(df_list, axis=1).reset_index()
    df_original_previsao = df_original_previsao.rename(columns={df_original_previsao.columns[0]: "Data"})

    print(" -> Gráfico 'original_vs_previsao_optuna.png' e DataFrame 'df_original_previsao' gerados!")

    # Ajuste de nomenclatura para bater com o formato do ExcelBuilder abaixo:
    df_gas_anual_save = df_gas_anual 

    print(" -> Gerando arquivo Excel...")

    # Nome único para a planilha
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    excel_output = f"Previsão_gasolina_etanol_{timestamp}.xlsx"

    # --- Configuração final com ExcelBuilder ---
    builder = ExcelBuilder(excel_output)
    builder.create_sheets([
        "Gasolina",
        "Etanol",
        "Etanol Reconstruido",
        "Etanol Reconstruido (MinT)",
        "Comparacao",
        "Original vs Previsao",
    ])

    # Sheet 1: Gasolina
    builder.add_dataframe_figure_pair("Gasolina", df_gas_mensal, os.path.join(PATH_PLOTS, "gasolina_prophet_mensal.png"), title=f"Previsão mensal da gasolina Prophet {particao}")
    builder.add_dataframe_figure_pair("Gasolina", df_gas_anual_save, os.path.join(PATH_PLOTS, "gasolina_prophet_anual.png"), title=f"Previsão anual da gasolina Prophet {particao}")
    builder.add_dataframe_figure_pair("Gasolina", df_gas_timesfm_save, os.path.join(PATH_PLOTS, "gasolina_timesfm_anual.png"), title="Previsão anual da gasolina TimesFM")

    # Sheet 2: Etanol
    builder.add_dataframe_figure_pair("Etanol", df_etanol_mensal, os.path.join(PATH_PLOTS, "etanol_prophet_mensal.png"), title=f"Previsão mensal do etanol Prophet {particao}")
    builder.add_dataframe_figure_pair("Etanol", df_etanol_anual_save, os.path.join(PATH_PLOTS, "etanol_prophet_anual.png"), title=f"Previsão anual do etanol Prophet {particao}")
    builder.add_dataframe_figure_pair("Etanol", df_etanol_timesfm_save, os.path.join(PATH_PLOTS, "etanol_timesfm_anual.png"), title="Previsão anual do etanol TimesFM")

    # Sheet 3: Etanol Reconstruído
    builder.add_dataframe_figure_pair("Etanol Reconstruido", df_etanol_recon_mensal, os.path.join(PATH_PLOTS, "etanol_reconstruido_mensal.png"), title="Previsão mensal do etanol reconstruído")
    builder.add_dataframe_figure_pair("Etanol Reconstruido", df_etanol_recon_anual, os.path.join(PATH_PLOTS, "etanol_reconstruido_anual.png"), title="Previsão anual do etanol reconstruído")

    # Sheet 4: Etanol Reconstruído (MinT)
    builder.add_dataframe_figure_pair("Etanol Reconstruido (MinT)", df_etanol_mint_mensal, os.path.join(PATH_PLOTS, "etanol_reconstruido_mint_mensal.png"), title="Previsão mensal do etanol reconstruído (MinT WLS_VAR)")
    builder.add_dataframe_figure_pair("Etanol Reconstruido (MinT)", df_etanol_mint_anual, os.path.join(PATH_PLOTS, "etanol_reconstruido_mint_anual.png"), title="Previsão anual do etanol reconstruído (MinT WLS_VAR)")

    # Sheet 5: Comparação
    builder.add_dataframe_figure_pair("Comparacao", df_comp_mensal, os.path.join(PATH_PLOTS, "comparacao_etanol_mensal.png"), title="Previsão mensal (Comparação)")
    builder.add_dataframe_figure_pair("Comparacao", df_comp_anual, os.path.join(PATH_PLOTS, "comparacao_etanol_anual.png"), title="Previsão anual (Comparação)")

    # Sheet 6: Original vs Previsão (Nova aba com 1 gráfico contendo as 3 variáveis via Optuna)
    builder.add_dataframe_figure_pair(
        "Original vs Previsao", 
        df_original_previsao, 
        os.path.join(PATH_PLOTS, "original_vs_previsao_optuna.png"), 
        title="Previsão (Prophet) - Gasolina, Ciclo Otto e Etanol"
    )


    # Sheet 7: resíduos do Prophet de gasolina e etanol.
    adicionar_analise_residuos(
        builder, series_dict, predictions_dict, particao
    )

    builder.save()
    builder.close()

    print("\n[SUCESSO] Processo concluído com sucesso!")
    print(f" -> Planilha gerada: {excel_output}")
    print(f" -> Gráficos exportados na pasta: '{PATH_PLOTS}/'")
    print(f" -> Arquivos .csv exportados na pasta: '{PATH_CSVS}/'")

    time.sleep(30)