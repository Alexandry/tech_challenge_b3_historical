from fastapi import APIRouter
from typing import List

from app.ml.features import build_features
from app.ml.forecast import train_simple_return_model, project_next_7_days
from app.utils.api_helpers import load_last_n_days, load_latest_model_artifact

router = APIRouter()

@router.get("/stocks/{ticker}")
def stock_detail(ticker: str):
    df = load_last_n_days(ticker, n=60)
    if df.empty:
        return {"error": "ticker sem dados"}

    df = df.sort_values("Data")
    hist_30 = df.tail(30)[["Data","Ticker","Abertura","Maxima","Minima","Fechamento","Fech_Ajustado"]]
    history = hist_30.to_dict(orient="records")

    art, metrics = load_latest_model_artifact(ticker)
    d1_pred = None
    p_up = None
    if art is not None:
        df_feat, feat_cols = build_features(df)
        if not df_feat.empty:
            X_last = df_feat[feat_cols].tail(1)
            p_up = float(art["model"].predict_proba(X_last)[:,1][0])
            d1_pred = int(p_up >= 0.5)

    proj = []
    reg_model, df2 = train_simple_return_model(df)
    if reg_model:
        proj = project_next_7_days(df, reg_model)
        proj = [{"d_plus": p["d"], "close_pred": p["close_pred"], "ret_pred": p["ret_pred"]} for p in proj]

    return {
        "ticker": ticker,
        "history_30d": history,
        "classification_d1": {"pred_up": d1_pred, "prob_up": p_up, "model_metrics": metrics},
        "projection_7d": proj
    }