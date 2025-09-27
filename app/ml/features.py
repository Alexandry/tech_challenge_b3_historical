# src/features.py
import pandas as pd
import numpy as np
from app.utils.config import COL_CLOSE_FOR_MODEL

# Nomes das colunas conforme seu banco
COL_DATA   = "Data"
COL_TICKER = "Ticker"
COL_OPEN   = "Abertura"
COL_HIGH   = "Maxima"
COL_LOW    = "Minima"
COL_CLOSE  = COL_CLOSE_FOR_MODEL  # usamos 'Fechamento' por padrão

def build_features(df: pd.DataFrame):
    """
    Recebe df de UM ticker com colunas:
    Data, Ticker, Abertura, Maxima, Minima, Fechamento, Fech_Ajustado

    Retorna:
      df_feat: df pronto (features + target) SEM vazamento temporal
      feature_cols: lista de colunas de features usadas
    """
    # Garante ordenação temporal
    df = df.copy()
    df[COL_DATA] = pd.to_datetime(df[COL_DATA])
    df = df.sort_values(COL_DATA).reset_index(drop=True)

    # -------- Label D+1 (subiu amanhã?) --------
    df["target"] = (df[COL_CLOSE].shift(-1) > df[COL_CLOSE]).astype(int)

    # -------- Features baseadas em preço --------
    # Retornos simples (percentuais)
    df["ret_1"]  = df[COL_CLOSE].pct_change(1)
    df["ret_5"]  = df[COL_CLOSE].pct_change(5)
    df["ret_10"] = df[COL_CLOSE].pct_change(10)

    # Volatilidades (desvio-padrão do retorno 1D)
    df["vol_5"]  = df["ret_1"].rolling(5).std()
    df["vol_10"] = df["ret_1"].rolling(10).std()

    # Médias móveis e relação curta/longa
    df["sma_5"]  = df[COL_CLOSE].rolling(5).mean()
    df["sma_10"] = df[COL_CLOSE].rolling(10).mean()
    df["sma_20"] = df[COL_CLOSE].rolling(20).mean()
    df["sma_5_vs_20"] = (df["sma_5"] - df["sma_20"]) / df["sma_20"]

    # Oscilador estocástico (sem volume)
    df["high_20"] = df[COL_HIGH].rolling(20).max()
    df["low_20"]  = df[COL_LOW].rolling(20).min()
    df["stoch_k"] = (df[COL_CLOSE] - df["low_20"]) / (df["high_20"] - df["low_20"])

    # Categoria: dia da semana (para OneHotEncoder)
    df["weekday"] = df[COL_DATA].dt.weekday  # 0=Seg .. 6=Dom

    # -------- LAG(+1) nas features para evitar vazamento --------
    feature_cols = [
        "ret_1","ret_5","ret_10",
        "vol_5","vol_10",
        "sma_5","sma_10","sma_20","sma_5_vs_20",
        "stoch_k","weekday"
    ]
    df[feature_cols] = df[feature_cols].shift(1)

    # Remove NaNs gerados por rolling/shift e a última linha sem label válido
    df = df.dropna().copy()

    return df, feature_cols
