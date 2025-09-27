from fastapi import APIRouter, Body
from typing import Optional, Dict, Any, List
from datetime import datetime

from app.db.db import get_client, list_tickers
from app.ml.train import train_one_ticker

router = APIRouter()

@router.post("/train")
def train_models(ticker: Optional[str] = Body(None, embed=True), version: Optional[str] = Body(None, embed=True)) -> Dict[str, Any]:
    """
    Treina modelos.
    - Se 'ticker' for fornecido, treina apenas esse ticker.
    - Se não for fornecido, treina todos os tickers presentes na coleção de preços.
    - 'version' permite sobrescrever a versão do artefato (opcional).
    Retorna métricas/erros por ticker.
    """
    if version is None:
        version = datetime.now().strftime("%Y%m%d")

    results: Dict[str, Any] = {}

    if ticker:
        try:
            metrics, path = train_one_ticker(ticker, version)
            results[ticker] = {"status": "ok", "metrics": metrics, "artifact_path": path}
        except Exception as e:
            results[ticker] = {"status": "error", "error": str(e)}
        return results

    # sem ticker: treina todos
    cli = get_client()
    try:
        tickers = list_tickers(cli)
    finally:
        cli.close()

    for t in tickers:
        try:
            metrics, path = train_one_ticker(t, version)
            results[t] = {"status": "ok", "metrics": metrics, "artifact_path": path}
        except Exception as e:
            results[t] = {"status": "error", "error": str(e)}

    return results