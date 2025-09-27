# src/train.py
import os
import joblib
import pandas as pd
import inspect
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

from app.db.db import get_client, prices_col, models_col, list_tickers
from .features import build_features
from app.utils.config import ARTIFACTS_DIR

def load_prices_for_ticker(ticker: str) -> pd.DataFrame:
    # Lê todos os candles de um ticker e devolve em DataFrame
    cli = get_client()
    cur = prices_col(cli).find({"Ticker": ticker}, {"_id": 0})
    return pd.DataFrame(list(cur))

def train_one_ticker(ticker: str, version: str):
    # Carrega dados crus
    df_raw = load_prices_for_ticker(ticker)
    if df_raw.empty or len(df_raw) < 20:
        raise RuntimeError(f"[{ticker}] poucos dados para treinar.")

    # Monta features/label (sem vazamento)
    df_feat, feature_cols = build_features(df_raw)

    # Separa X (features) e y (target)
    X = df_feat[feature_cols].copy()
    y = df_feat["target"].astype(int).copy()

    # Define quais colunas são categóricas vs numéricas
    cat_cols = ["weekday"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # Pré-processamento: padroniza numéricos e faz OneHot em 'weekday'
    # Compatibilidade com diferentes versões do scikit-learn:
    # parâmetro 'sparse' foi renomeado para 'sparse_output' em versões mais novas.
    ohe_kwargs = {}
    if 'sparse_output' in inspect.signature(OneHotEncoder).parameters:
        ohe_kwargs['sparse_output'] = False
    else:
        ohe_kwargs['sparse'] = False

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", **ohe_kwargs), cat_cols)
        ]
    )

    # Modelo baseline interpretável
    model = LogisticRegression(max_iter=1000)

    # Pipeline: pre-processing + modelo
    pipe = Pipeline([
        ("pre", pre),
        ("clf", model)
    ])

    # Split temporal: última fatia é teste (20%), sem shuffle
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Treino
    pipe.fit(X_train, y_train)

    # Avaliação
    proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_up": float(f1_score(y_test, y_pred)),
        "auc": float(roc_auc_score(y_test, proba))
    }

    print(f"\n[{ticker}] métricas teste:", metrics)
    print(classification_report(y_test, y_pred, digits=4))

    # Exporta artefato
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    artifact_path = os.path.join(ARTIFACTS_DIR, f"{ticker}_{version}.joblib")
    joblib.dump(
        {"model": pipe, "features": feature_cols, "version": version, "ticker": ticker},
        artifact_path
    )

    # Salva metadados no Mongo
    cli = get_client()
    models_col(cli).update_one(
        {"ticker": ticker, "version": version},
        {"$set": {
            "ticker": ticker,
            "version": version,
            "features": feature_cols,
            "metrics": metrics,
            "artifact_path": artifact_path
        }},
        upsert=True
    )

    return metrics, artifact_path

def main():
    version = datetime.now().strftime("%Y%m%d")
    cli = get_client()
    tickers = list_tickers(cli)
    if not tickers:
        raise RuntimeError("Nenhum ticker encontrado na coleção 'prices'.")

    print(f"Treinando {len(tickers)} tickers | versão {version}")
    for t in tickers:
        try:
            m, p = train_one_ticker(t, version)
            print(f"[{t}] OK → {m} | {p}")
        except Exception as e:
            print(f"[{t}] ERRO:", e)

if __name__ == "__main__":
    main()
