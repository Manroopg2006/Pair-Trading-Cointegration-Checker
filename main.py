import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

# Fetch data
tickers = ["KO", "PEP"]
data = yf.download(tickers, start="2022-01-01")["Close"]
data.dropna(inplace=True)

# Rolling cointegration
window = 180
pvalues = []
dates = []

for i in range(window, len(data)):
    window_data = data.iloc[i-window:i]
    _, pvalue, _ = coint(window_data["KO"], window_data["PEP"])
    pvalues.append(pvalue)
    dates.append(data.index[i])

pvalues = pd.Series(pvalues, index=dates)

breakdown_dates = pvalues[pvalues < 0.05]
print("Cointegrated periods:")
print(breakdown_dates)

# Hedge ratio
model = sm.OLS(data["KO"], sm.add_constant(data["PEP"])).fit()
hedge_ratio = model.params["PEP"]
print(f"Hedge ratio: {hedge_ratio:.4f}")

# Spread
spread = data["KO"] - hedge_ratio * data["PEP"]

# Z-score
roll_mean = spread.rolling(180).mean()
roll_std = spread.rolling(180).std()
zscore = (spread - roll_mean) / roll_std

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(spread.index, spread, label="Spread")
ax1.axhline(spread.mean(), color="red", linestyle="--", label="Mean")
ax1.set_title("KO - PEP Spread")
ax1.legend()

ax2.plot(zscore.index, zscore, label="Z-score")
ax2.axhline(2, color="red", linestyle="--")
ax2.axhline(-2, color="green", linestyle="--")
ax2.set_title("Z-score")
ax2.legend()

plt.tight_layout()
plt.show()