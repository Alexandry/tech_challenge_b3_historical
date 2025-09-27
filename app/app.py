# src/app.py
from fastapi import FastAPI

from app.routes import market, stocks, train

app = FastAPI(title="Stock ML API", version="1.0")

# incluir routers
app.include_router(market.router, prefix="", tags=["market"])
app.include_router(stocks.router, prefix="", tags=["stocks"])
app.include_router(train.router, prefix="", tags=["train"])
