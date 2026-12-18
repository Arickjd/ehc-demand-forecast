print("Processando: Gasolina - TimesFM...")
df_gas = (
    pd.read_excel(excel_file, sheet_name="Demanda Ciclo Otto (ANP)")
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

ultimo_mes = df_gas["ds"].max().month
meses_faltantes = 12 - ultimo_mes
tam_horizonte = 120 + meses_faltantes

MODEL_PATH_FOUNDATION = "../../TimesFM3"

forecaster = TimesFM3Forecaster.from_pretrained(
    MODEL_PATH_FOUNDATION,
    per_core_batch_size=4,
    local_files_only=True
)

# Preparar os dados
context = df_gas['y'].values.astype(np.float32)
# Gerar a previsão utilizando o TimesFM 3.0
torch_out = forecaster.predict(
    context=context,
    horizon=tam_horizonte,
    return_quantiles=True
)

# ---------------------------------------------------------
# CORREÇÃO: Transformação robusta de Array para DataFrame
# ---------------------------------------------------------
if isinstance(torch_out.forecast, pd.DataFrame):
    forecast_values = torch_out.forecast.copy()
else:
    # Cria o DataFrame explicitamente e nomeia a previsão central
    # como 'timesfm' (como esperado pelo seu código do plot)
    forecast_values = pd.DataFrame({
        "timesfm": np.array(torch_out.forecast).flatten()
    })
    
    # Extrair os quantis caso eles tenham vindo na saída
    if hasattr(torch_out, 'quantiles') and torch_out.quantiles is not None:
        q_array = np.array(torch_out.quantiles)
        
        # Remove dimensão de batch se existir (ex: de (1, horizon, 9) para (horizon, 9))
        if q_array.ndim == 3:
            q_array = q_array[0]
            
        # O TimesFM normalmente retorna 9 quantis (do p10 ao p90).
        if q_array.shape[-1] >= 9:
            forecast_values["timesfm-q-0.1"] = q_array[:, 0]   # Índice 0 = p10
            forecast_values["timesfm-q-0.9"] = q_array[:, -1]  # Último Índice = p90
        else:
            # Fallback
            forecast_values["timesfm-q-0.1"] = forecast_values["timesfm"]
            forecast_values["timesfm-q-0.9"] = forecast_values["timesfm"]
    else:
        # Fallback caso não haja quantis na saída
        forecast_values["timesfm-q-0.1"] = forecast_values["timesfm"]
        forecast_values["timesfm-q-0.9"] = forecast_values["timesfm"]
# ---------------------------------------------------------

# Gerar as datas futuras correspondentes à previsão (mensal)
last_date = pd.to_datetime(df_gas['ds'].iloc[-1])
forecast_dates = pd.date_range(
    start=last_date + pd.DateOffset(months=1),
    periods=tam_horizonte,
    freq='MS'
)

# Agora funciona perfeitamente, pois forecast_values é um DataFrame
forecast_values['ds'] = forecast_dates

# Usando reset_index() para evitar ambiguidade do "ds" no merge
df_gas_anual_FM = df_gas.drop(columns=["unique_id"]).set_index("ds").resample("YE").sum().reset_index()

serie_df = forecast_values.copy()
serie_df["ds"] = pd.to_datetime(serie_df["ds"])

# Remoção segura da coluna unique_id caso ela exista
if "unique_id" in serie_df.columns:
    serie_df = serie_df.drop(columns=["unique_id"])
    
serie_df_anual = serie_df.set_index("ds").resample("YE").sum().reset_index()

# Corrigir o ano de transição
ultimo_ano_hist = df_gas["ds"].dt.year.max()
primeiro_ano_forecast = forecast_values["ds"].dt.year.min()

if ultimo_ano_hist == primeiro_ano_forecast:
    ano_transicao = ultimo_ano_hist
    
    hist_parcial = df_gas[df_gas["ds"].dt.year == ano_transicao].copy()
    forecast_parcial = forecast_values[forecast_values["ds"].dt.year == ano_transicao].copy()
    
    valor_anual = hist_parcial["y"].sum() + forecast_parcial["timesfm"].sum()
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
        
        # Remover intervalo do primeiro ano previsto 
        serie_df_anual.loc[mask_prev, ["timesfm-q-0.1", "timesfm-q-0.9"]] = np.nan

# Plot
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
plt.show()