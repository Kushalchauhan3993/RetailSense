"""
RetailSense - Week 5: Evaluation, Comparison & Optimization
Run: python notebooks/week5_evaluation.py
"""

import sys, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
import tensorflow as tf

from src.data_processing.preprocessor import SalesPreprocessor

os.makedirs("notebooks/charts", exist_ok=True)
plt.style.use("dark_background")
COLORS = ["#00d4ff", "#ff6b35", "#a8ff78", "#ff9a9e", "#c77dff"]

# ── Load data ─────────────────────────────────────────────────────────────────
proc  = SalesPreprocessor("data/raw/supermarket_sales.csv")
df    = proc.load_data()
df    = proc.clean_data(df)
daily = proc.aggregate_daily(df)

series     = daily.set_index("Date")["Total_Sales"]
dates      = daily["Date"].values
train      = series.iloc[:-60]
test       = series.iloc[-60:]
test_dates = daily["Date"].iloc[-60:].values
actual     = test.values

print("=" * 55)
print("STEP A: RELOAD BOTH MODELS")
print("=" * 55)

# ── Reload SARIMA ─────────────────────────────────────────────────────────────
import joblib
arima_model = joblib.load("data/processed/arima_model.pkl")
arima_preds = np.maximum(arima_model.forecast(steps=60), 0)
print("SARIMA model loaded ✓")

# ── Reload LSTM ───────────────────────────────────────────────────────────────
LOOKBACK     = 30
lstm_model   = tf.keras.models.load_model("data/processed/lstm_model.keras")
scaler       = MinMaxScaler()
train_scaled = scaler.fit_transform(train.values.reshape(-1,1)).flatten()
full_scaled  = scaler.transform(series.values.reshape(-1,1)).flatten()
seed_seq     = full_scaled[-(LOOKBACK + 60):-60]

preds_scaled = []
current_seq  = seed_seq.copy()
for _ in range(60):
    x_in = current_seq[-LOOKBACK:].reshape(1, LOOKBACK, 1)
    pred = lstm_model.predict(x_in, verbose=0)[0, 0]
    preds_scaled.append(pred)
    current_seq = np.append(current_seq, pred)

lstm_preds = np.maximum(
    scaler.inverse_transform(np.array(preds_scaled).reshape(-1,1)).flatten(), 0)
print("LSTM model loaded ✓")

# ── Step B: Side-by-side metrics ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP B: MODEL COMPARISON — METRICS")
print("=" * 55)

def get_metrics(actual, preds, name):
    mae  = mean_absolute_error(actual, preds)
    rmse = np.sqrt(mean_squared_error(actual, preds))
    nz   = actual > 50
    mape = np.mean(np.abs((actual[nz]-preds[nz])/actual[nz]))*100
    r2   = 1 - np.sum((actual-preds)**2) / np.sum((actual-actual.mean())**2)
    print(f"\n  {name}")
    print(f"  {'MAE':<8}: Rs. {mae:,.2f}")
    print(f"  {'RMSE':<8}: Rs. {rmse:,.2f}")
    print(f"  {'MAPE':<8}: {mape:.2f}%")
    print(f"  {'R²':<8}: {r2:.4f}  (1.0 = perfect, 0 = baseline)")
    return {"name": name, "MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}

sarima_metrics = get_metrics(actual, arima_preds, "SARIMA (2,1,2)x(1,1,1,7)")
lstm_metrics   = get_metrics(actual, lstm_preds,  "LSTM   Bidirectional(64→32)")

# Winner per metric
print("\n  WINNER PER METRIC:")
print(f"  MAE  → {'LSTM' if lstm_metrics['MAE']  < sarima_metrics['MAE']  else 'SARIMA'}")
print(f"  RMSE → {'LSTM' if lstm_metrics['RMSE'] < sarima_metrics['RMSE'] else 'SARIMA'}")
print(f"  R²   → {'LSTM' if lstm_metrics['R2']   > sarima_metrics['R2']   else 'SARIMA'}")

# ── Chart 15: Side-by-side forecast comparison ────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

# SARIMA
ax1.plot(test_dates, actual,      color="white",    lw=1.5, label="Actual")
ax1.plot(test_dates, arima_preds, color=COLORS[0],  lw=1.5, ls="--", label=f"SARIMA  MAE:Rs.{sarima_metrics['MAE']:.0f}")
ax1.set_title("SARIMA Forecast vs Actual", fontsize=12)
ax1.set_ylabel("Sales (Rs.)")
ax1.legend(loc="upper left")

# LSTM
ax2.plot(test_dates, actual,     color="white",   lw=1.5, label="Actual")
ax2.plot(test_dates, lstm_preds, color=COLORS[1], lw=1.5, ls="--", label=f"LSTM    MAE:Rs.{lstm_metrics['MAE']:.0f}")
ax2.set_title("LSTM Forecast vs Actual", fontsize=12)
ax2.set_ylabel("Sales (Rs.)")
ax2.set_xlabel("Date")
ax2.legend(loc="upper left")

for ax in [ax1, ax2]:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

plt.suptitle("SARIMA vs LSTM — 60-Day Test Forecast Comparison", fontsize=13)
plt.tight_layout()
plt.savefig("notebooks/charts/15_model_comparison.png", dpi=120)
plt.close()
print("\nChart 15 saved: Side-by-side Comparison")

# ── Chart 16: Residual analysis ───────────────────────────────────────────────
sarima_resid = actual - arima_preds
lstm_resid   = actual - lstm_preds

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# SARIMA residuals over time
axes[0,0].plot(test_dates, sarima_resid, color=COLORS[0], lw=1.0)
axes[0,0].axhline(0, color="white", ls="--", lw=0.8, alpha=0.6)
axes[0,0].set_title("SARIMA Residuals Over Time", fontsize=11)
axes[0,0].set_ylabel("Error (Rs.)")

# SARIMA residual histogram
axes[0,1].hist(sarima_resid, bins=20, color=COLORS[0], alpha=0.8, edgecolor="white", lw=0.3)
axes[0,1].axvline(0, color="white", ls="--", lw=0.8)
axes[0,1].set_title(f"SARIMA Residual Distribution  mean={sarima_resid.mean():.0f}", fontsize=11)
axes[0,1].set_xlabel("Error (Rs.)")

# LSTM residuals over time
axes[1,0].plot(test_dates, lstm_resid, color=COLORS[1], lw=1.0)
axes[1,0].axhline(0, color="white", ls="--", lw=0.8, alpha=0.6)
axes[1,0].set_title("LSTM Residuals Over Time", fontsize=11)
axes[1,0].set_ylabel("Error (Rs.)")

# LSTM residual histogram
axes[1,1].hist(lstm_resid, bins=20, color=COLORS[1], alpha=0.8, edgecolor="white", lw=0.3)
axes[1,1].axvline(0, color="white", ls="--", lw=0.8)
axes[1,1].set_title(f"LSTM Residual Distribution  mean={lstm_resid.mean():.0f}", fontsize=11)
axes[1,1].set_xlabel("Error (Rs.)")

plt.suptitle("Residual Analysis — SARIMA vs LSTM", fontsize=13)
plt.tight_layout()
plt.savefig("notebooks/charts/16_residual_analysis.png", dpi=120)
plt.close()
print("Chart 16 saved: Residual Analysis")

# ── Chart 17: Metrics bar chart ───────────────────────────────────────────────
metrics_df = pd.DataFrame([sarima_metrics, lstm_metrics])

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col, label in zip(axes, ["MAE","RMSE","R2"], ["MAE (Rs.)","RMSE (Rs.)","R² Score"]):
    bars = ax.bar(metrics_df["name"], metrics_df[col],
                  color=[COLORS[0], COLORS[1]], alpha=0.85,
                  edgecolor="white", linewidth=0.4)
    ax.set_title(label, fontsize=12)
    ax.set_ylabel(label)
    for bar, val in zip(bars, metrics_df[col]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() * 1.02,
                f"{val:.0f}" if col != "R2" else f"{val:.4f}",
                ha="center", fontsize=9, color="white")
    ax.set_xticklabels(["SARIMA","LSTM"], fontsize=10)

plt.suptitle("Model Performance Comparison", fontsize=13)
plt.tight_layout()
plt.savefig("notebooks/charts/17_metrics_comparison.png", dpi=120)
plt.close()
print("Chart 17 saved: Metrics Bar Chart")

# ── Step C: Hyperparameter tuning — LSTM lookback ─────────────────────────────
print("\n" + "=" * 55)
print("STEP C: HYPERPARAMETER TUNING — LSTM LOOKBACK")
print("=" * 55)
print("Testing lookback = 7, 14, 21, 30 days...\n")

lookback_results = []

for lb in [7, 14, 21, 30]:
    scaler_lb    = MinMaxScaler()
    tr_scaled_lb = scaler_lb.fit_transform(train.values.reshape(-1,1)).flatten()
    fl_scaled_lb = scaler_lb.transform(series.values.reshape(-1,1)).flatten()

    X_lb, y_lb = [], []
    for i in range(lb, len(tr_scaled_lb)):
        X_lb.append(tr_scaled_lb[i-lb:i])
        y_lb.append(tr_scaled_lb[i])
    X_lb = np.array(X_lb)[..., np.newaxis]
    y_lb = np.array(y_lb)

    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(lb, 1)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(1)
    ])
    m.compile(optimizer="adam", loss="mse")
    m.fit(X_lb, y_lb, epochs=20, batch_size=16,
          validation_split=0.1, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,
                     restore_best_weights=True)])

    seed_lb  = fl_scaled_lb[-(lb+60):-60]
    ps_lb    = []
    cur_lb   = seed_lb.copy()
    for _ in range(60):
        xi = cur_lb[-lb:].reshape(1, lb, 1)
        p  = m.predict(xi, verbose=0)[0,0]
        ps_lb.append(p)
        cur_lb = np.append(cur_lb, p)

    pr_lb = np.maximum(
        scaler_lb.inverse_transform(np.array(ps_lb).reshape(-1,1)).flatten(), 0)
    mae_lb = mean_absolute_error(actual, pr_lb)
    lookback_results.append({"lookback": lb, "MAE": round(mae_lb, 2)})
    print(f"  Lookback {lb:2d} days → MAE: Rs. {mae_lb:,.2f}")

best_lb = min(lookback_results, key=lambda x: x["MAE"])
print(f"\n  Best lookback: {best_lb['lookback']} days (MAE: Rs.{best_lb['MAE']:,.2f})")

# ── Chart 18: Lookback tuning ─────────────────────────────────────────────────
lb_df = pd.DataFrame(lookback_results)
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar([str(r["lookback"])+" days" for r in lookback_results],
              [r["MAE"] for r in lookback_results],
              color=COLORS[2], alpha=0.85, edgecolor="white", lw=0.4)
best_idx = [r["lookback"] for r in lookback_results].index(best_lb["lookback"])
bars[best_idx].set_color(COLORS[1])
for bar, val in zip(bars, [r["MAE"] for r in lookback_results]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
            f"Rs.{val:.0f}", ha="center", fontsize=9, color="white")
ax.set_title("LSTM Hyperparameter Tuning — Lookback Window", fontsize=12)
ax.set_xlabel("Lookback (days)")
ax.set_ylabel("MAE (Rs.)")
plt.tight_layout()
plt.savefig("notebooks/charts/18_lookback_tuning.png", dpi=120)
plt.close()
print("\nChart 18 saved: Lookback Tuning")

# ── Step D: Error analysis ────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP D: ERROR ANALYSIS — WHERE DO MODELS FAIL?")
print("=" * 55)

test_df = pd.DataFrame({
    "Date":         pd.to_datetime(test_dates),
    "Actual":       actual,
    "SARIMA_Pred":  arima_preds,
    "LSTM_Pred":    lstm_preds,
    "SARIMA_Error": np.abs(sarima_resid),
    "LSTM_Error":   np.abs(lstm_resid),
})
test_df["DayOfWeek"] = test_df["Date"].dt.day_name()

dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow_err = test_df.groupby("DayOfWeek")[["SARIMA_Error","LSTM_Error"]].mean()
dow_err = dow_err.reindex([d for d in dow_order if d in dow_err.index])

print("\n  Avg absolute error by day of week:")
print(f"  {'Day':<12} {'SARIMA':>12} {'LSTM':>12}")
print("  " + "-"*38)
for day, row in dow_err.iterrows():
    winner = "← SARIMA better" if row["SARIMA_Error"] < row["LSTM_Error"] else "← LSTM better"
    print(f"  {day:<12} Rs.{row['SARIMA_Error']:>8,.0f}  Rs.{row['LSTM_Error']:>8,.0f}  {winner}")

# worst prediction days
print("\n  Top 5 hardest days to predict (highest LSTM error):")
worst = test_df.nlargest(5, "LSTM_Error")[["Date","Actual","LSTM_Pred","LSTM_Error"]]
for _, row in worst.iterrows():
    print(f"  {str(row['Date'].date())}  Actual: Rs.{row['Actual']:,.0f}  "
          f"Predicted: Rs.{row['LSTM_Pred']:,.0f}  Error: Rs.{row['LSTM_Error']:,.0f}")

# ── Final Summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("WEEK 5 EVALUATION SUMMARY")
print("=" * 55)
print(f"\n  SARIMA  MAE: Rs.{sarima_metrics['MAE']:,.2f}  "
      f"RMSE: Rs.{sarima_metrics['RMSE']:,.2f}  R²: {sarima_metrics['R2']:.4f}")
print(f"  LSTM    MAE: Rs.{lstm_metrics['MAE']:,.2f}  "
      f"RMSE: Rs.{lstm_metrics['RMSE']:,.2f}  R²: {lstm_metrics['R2']:.4f}")
print(f"\n  Best lookback found : {best_lb['lookback']} days")
print(f"\n  Charts saved: 15_model_comparison, 16_residual_analysis,")
print(f"                17_metrics_comparison, 18_lookback_tuning")