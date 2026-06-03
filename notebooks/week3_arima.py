"""
RetailSense - Week 3: ARIMA / SARIMA Deep Dive
Run: python notebooks/week3_arima.py
"""

import sys, os
sys.path.insert(0, os.path.abspath("."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_processing.preprocessor import SalesPreprocessor

os.makedirs("notebooks/charts", exist_ok=True)
plt.style.use("dark_background")
COLORS = ["#00d4ff", "#ff6b35", "#a8ff78", "#ff9a9e"]

# ── Load data ─────────────────────────────────────────────────────────────────
proc  = SalesPreprocessor("data/raw/supermarket_sales.csv")
df    = proc.load_data()
df    = proc.clean_data(df)
daily = proc.aggregate_daily(df)

series = daily.set_index("Date")["Total_Sales"]
train  = series.iloc[:-60]
test   = series.iloc[-60:]

print("=" * 55)
print("STEP A: DATA LOADED")
print("=" * 55)
print(f"Total days : {len(series)}")
print(f"Train days : {len(train)}  ({train.index[0].date()} → {train.index[-1].date()})")
print(f"Test days  : {len(test)}   ({test.index[0].date()} → {test.index[-1].date()})")
print(f"Train mean : Rs. {train.mean():,.2f}")
print(f"Test mean  : Rs. {test.mean():,.2f}")

# ── Step B: Stationarity Test ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP B: STATIONARITY CHECK (ADF TEST)")
print("=" * 55)

result = adfuller(train.dropna())
print(f"ADF Statistic : {result[0]:.4f}")
print(f"p-value       : {result[1]:.6f}")
print(f"Critical 1%   : {result[4]['1%']:.4f}")
print(f"Critical 5%   : {result[4]['5%']:.4f}")

if result[1] <= 0.05:
    print("\nResult → STATIONARY ✅  (p < 0.05 → no differencing needed → d=0 or d=1)")
else:
    print("\nResult → NON-STATIONARY ❌  (need differencing → d=1)")

# ── Step C: ACF / PACF plots ──────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))

plot_pacf(train.dropna(), lags=30, ax=ax1, color=COLORS[0])
ax1.set_title("PACF — Tells us p (AR order)", fontsize=12)
ax1.set_xlabel("Lags (days)")
ax1.axhline(y=0, color="white", linewidth=0.5)

plot_acf(train.dropna(), lags=30, ax=ax2, color=COLORS[1])
ax2.set_title("ACF — Tells us q (MA order)", fontsize=12)
ax2.set_xlabel("Lags (days)")
ax2.axhline(y=0, color="white", linewidth=0.5)

plt.suptitle("ACF & PACF — Choosing p and q for ARIMA", fontsize=13)
plt.tight_layout()
plt.savefig("notebooks/charts/10_acf_pacf.png", dpi=120)
plt.close()
print("\nChart 10 saved: ACF / PACF")

# ── Step D: Fit SARIMA ────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP D: FITTING SARIMA (2,1,2)x(1,1,1,7)")
print("=" * 55)
print("Training... (takes ~10-20 seconds)")

model = SARIMAX(
    train,
    order=(2, 1, 2),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)
model_fit = model.fit(disp=False)

print(f"\nModel fitted!")
print(f"AIC  : {model_fit.aic:.2f}   (lower = better fit)")
print(f"BIC  : {model_fit.bic:.2f}   (lower = better fit)")
print(f"HQIC : {model_fit.hqic:.2f}")

# ── Step E: Forecast on test set ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP E: FORECAST vs ACTUAL (60-day test)")
print("=" * 55)

forecast_obj = model_fit.get_forecast(steps=60)
forecast     = forecast_obj.predicted_mean
conf_int     = forecast_obj.conf_int()
forecast     = np.maximum(forecast, 0)

actual = test.values
preds  = forecast.values

mae  = mean_absolute_error(actual, preds)
rmse = np.sqrt(mean_squared_error(actual, preds))
non_zero = actual > 50
mape = np.mean(np.abs((actual[non_zero] - preds[non_zero]) / actual[non_zero])) * 100

print(f"MAE  : {mae:.2f}   (avg error per day in Rs.)")
print(f"RMSE : {rmse:.2f}  (penalises large errors more)")
print(f"MAPE : {mape:.2f}% (% error — lower is better)")

# ── Chart: Forecast vs Actual ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))

# Last 90 days of train for context
ax.plot(train.iloc[-90:].index, train.iloc[-90:].values,
        color=COLORS[0], linewidth=1.2, label="Train (last 90 days)")

# Actual test
ax.plot(test.index, actual,
        color="white", linewidth=1.5, linestyle="-", label="Actual (test)")

# Forecast
ax.plot(test.index, preds,
        color=COLORS[1], linewidth=1.5, linestyle="--", label="SARIMA Forecast")

# Confidence interval
ax.fill_between(test.index,
                np.maximum(conf_int.iloc[:, 0], 0),
                conf_int.iloc[:, 1],
                color=COLORS[1], alpha=0.15, label="95% Confidence Interval")

ax.axvline(x=test.index[0], color="white", linestyle=":", linewidth=1, alpha=0.6)
ax.set_title(f"SARIMA Forecast vs Actual  |  MAE: Rs.{mae:.0f}  |  RMSE: Rs.{rmse:.0f}", fontsize=13)
ax.set_xlabel("Date")
ax.set_ylabel("Daily Sales (Rs.)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("notebooks/charts/11_sarima_forecast.png", dpi=120)
plt.close()
print("\nChart 11 saved: SARIMA Forecast vs Actual")

# ── Step F: 30-day future forecast ───────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP F: FUTURE FORECAST (next 30 days)")
print("=" * 55)

future_model = SARIMAX(
    series,
    order=(2, 1, 2),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)
future_fit     = future_model.fit(disp=False)
future_fc      = future_fit.get_forecast(steps=30)
future_preds   = np.maximum(future_fc.predicted_mean, 0)
future_ci      = future_fc.conf_int()

print("Next 30 days forecast:")
print(f"{'Date':<15} {'Predicted Sales':>17}")
print("-" * 33)
for date, val in list(zip(future_preds.index, future_preds.values))[:10]:
    print(f"{str(date.date()):<15} Rs. {val:>10,.2f}")
print(f"  ... (showing first 10 of 30)")
print(f"\nTotal predicted (30 days) : Rs. {future_preds.sum():,.2f}")
print(f"Avg predicted per day     : Rs. {future_preds.mean():,.2f}")

# Chart: Future forecast
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(series.iloc[-90:].index, series.iloc[-90:].values,
        color=COLORS[0], linewidth=1.2, label="Historical (last 90 days)")
ax.plot(future_preds.index, future_preds.values,
        color=COLORS[1], linewidth=2.0, linestyle="--", label="30-day Forecast")
ax.fill_between(future_preds.index,
                np.maximum(future_ci.iloc[:, 0], 0),
                future_ci.iloc[:, 1],
                color=COLORS[1], alpha=0.2, label="95% CI")
ax.axvline(x=future_preds.index[0], color="white", linestyle=":", linewidth=1, alpha=0.6)
ax.set_title("SARIMA — 30-Day Future Sales Forecast", fontsize=13)
ax.set_xlabel("Date")
ax.set_ylabel("Daily Sales (Rs.)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("notebooks/charts/12_future_forecast.png", dpi=120)
plt.close()
print("\nChart 12 saved: 30-Day Future Forecast")

# ── Final Summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("WEEK 3 ARIMA SUMMARY")
print("=" * 55)
print(f"Model          : SARIMA (2,1,2) x (1,1,1,7)")
print(f"AIC            : {model_fit.aic:.2f}")
print(f"MAE            : Rs. {mae:.2f}")
print(f"RMSE           : Rs. {rmse:.2f}")
print(f"MAPE           : {mape:.2f}%")
print(f"30-day total   : Rs. {future_preds.sum():,.2f}")
print(f"30-day avg/day : Rs. {future_preds.mean():,.2f}")
print(f"\nCharts saved   : 10_acf_pacf, 11_sarima_forecast, 12_future_forecast")``