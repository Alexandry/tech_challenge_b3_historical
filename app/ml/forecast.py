# src/forecast.py
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Colunas do schema
COL_DATA   = "Data"
COL_CLOSE  = "Fech_Ajustado" 

def _make_regression_features(df: pd.DataFrame):
    """Cria lags de retorno para regressão do retorno de 1 dia."""
    df = df.sort_values(COL_DATA).copy()
    df["ret"] = df[COL_CLOSE].pct_change()
    for k in [1,2,3,5,10]:
        df[f"ret_lag_{k}"] = df["ret"].shift(k)
    df = df.dropna().copy()
    X = df[[c for c in df.columns if c.startswith("ret_lag_")]]
    y = df["ret"]
    return df, X, y

def train_simple_return_model(df: pd.DataFrame):
    """Treina uma regressão linear para prever retorno diário."""
    df2, X, y = _make_regression_features(df)
    if len(df2) < 60:
        return None, None
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lin", LinearRegression())
    ])
    pipe.fit(X, y)
    return pipe, df2

def project_next_7_days(df: pd.DataFrame, model):
    """
    Projeta preço dos próximos 7 dias:
    - Previne lags a cada passo
    - Atualiza close iterativamente
    """
    hist = df.sort_values(COL_DATA).copy()
    last_close = float(hist[COL_CLOSE].iloc[-1])

    tmp = hist[[COL_DATA, COL_CLOSE]].copy()
    tmp["ret"] = tmp[COL_CLOSE].pct_change()

    preds = []
    for step in range(7):
        # monta vetor de lags para o "dia seguinte"
        row = {f"ret_lag_{k}": float(tmp["ret"].iloc[-k]) for k in [1,2,3,5,10]}
        X_last = pd.DataFrame([row])
        # prevê retorno do próximo dia
        ret_pred = float(model.predict(X_last)[0])
        # atualiza o preço estimado
        last_close = last_close * (1 + ret_pred)
        preds.append({"d": step+1, "ret_pred": ret_pred, "close_pred": last_close})
        # adiciona retorno previsto para servir de lag no próximo passo
        tmp.loc[len(tmp)] = [None, last_close, ret_pred]

    return preds
