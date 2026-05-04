from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

def clean(series):
    return [None if pd.isna(x) else x for x in series]

@app.get("/analyze")
def analyze(ticker1: str = "KO", ticker2: str = "PEP", start: str = "2022-01-01"):

    # Fetch data
    data = yf.download([ticker1, ticker2], start=start)["Close"]
    data.dropna(inplace=True)

    # Hedge ratio
    model = sm.OLS(data[ticker1], sm.add_constant(data[ticker2])).fit()
    hedge_ratio = model.params[ticker2]

    # Spread and z-score
    spread = data[ticker1] - hedge_ratio * data[ticker2]
    roll_mean = spread.rolling(180).mean()
    roll_std = spread.rolling(180).std()
    zscore = (spread - roll_mean) / roll_std

    # Rolling cointegration
    window = 180
    pvalues = []
    dates = []
    for i in range(window, len(data)):
        window_data = data.iloc[i-window:i]
        _, pvalue, _ = coint(window_data[ticker1], window_data[ticker2])
        pvalues.append(pvalue)
        dates.append(data.index[i])
    pvalues = pd.Series(pvalues, index=dates)

    # Overall cointegration
    _, overall_pvalue, _ = coint(data[ticker1], data[ticker2])

    return JSONResponse(content={
        "dates": data.index.strftime("%Y-%m-%d").tolist(),
        "ticker1_prices": clean(data[ticker1].round(2)),
        "ticker2_prices": clean(data[ticker2].round(2)),
        "spread": clean(spread.round(4)),
        "zscore": clean(zscore.round(4)),
        "rolling_pvalues": clean(pvalues.round(4)),
        "rolling_dates": pvalues.index.strftime("%Y-%m-%d").tolist(),
        "hedge_ratio": round(float(hedge_ratio), 4),
        "overall_pvalue": round(float(overall_pvalue), 4),
        "cointegrated": bool(overall_pvalue < 0.05)
    })