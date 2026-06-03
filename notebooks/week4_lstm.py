"""
RetailSense - Week 4: LSTM Neural Network
Run: python notebooks/week4_lstm.py
"""

import sys, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF info messages
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

from src.data_processing.preprocessor import SalesPreprocessor

os.makedirs("notebooks/charts", exist_ok=True)
plt.style.use("dark_background")
COLORS = ["#00d4ff", "#ff6b35", "#a8ff78", "#ff9a9e"]

# ── Load data ─────────────────────────────────────────────────────────────────
proc  = SalesPreprocessor("data/raw/supermarket_sales.csv")
df    = proc.load_data()
df    = proc.clean_data(df)
daily = proc.aggregate_daily(df)

series     = daily.set_index("Date")["Total_Sales"].values.astype(float)
dates      = daily["Date"].values
train_vals = series[:-60]
test_vals  = series[-60:]
test_dates = dates[-60:]

print("=" * 55)
print("STEP A: DATA READY FOR LSTM")
print("=" * 55)
print(f"Total days   : {len(series)}")
print(f"Train days   : {len(train_vals)}")
print(f"Test days    : {len(test_vals)}")
print(f"Value range  : Rs.{series.min():.0f} → Rs.{series.max():.0f}")

# ── Step B: Scale data ─────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP B: MINMAXSCALER (0 to 1)")
print("=" * 55)

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_vals.reshape(-1, 1)).flatten()

print(f"Before scaling → min: {train_vals.min():.2f}  max: {train_vals.max():.2f}")
print(f"After scaling  → min: {train_scaled.min():.4f}  max: {train_scaled.max():.4f}")
print("✅ All values now between 0 and 1")

# ── Step C: Create sliding window sequences ───────────────────────────────
print("\n" + "=" * 55)
print("STEP C: SLIDING WINDOW SEQUENCES (lookback=30)")
print("=" * 55)

LOOKBACK = 30

def make_sequences(data, lookback):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback : i])
        y.append(data[i])
    return np.array(X)[..., np.newaxis], np.array(y)

X_train, y_train = make_sequences(train_scaled, LOOKBACK)

print(f"X_train shape : {X_train.shape}  → (samples, lookback, features)")
print(f"y_train shape : {y_train.shape}  → (samples,)")
print(f"\nExample — Window 1:")
print(f"  Input  : days 1–30  → {X_train[0].flatten()[:5].round(3)} ...")
print(f"  Target : day 31     → {y_train[0]:.4f}")
print(f"\nExample — Window 2:")
print(f"  Input  : days 2–31  → {X_train[1].flatten()[:5].round(3)} ...")
print(f"  Target : day 32     → {y_train[1]:.4f}")

# ── Step D: Build the LSTM model ──────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP D: BUILDING LSTM ARCHITECTURE")
print("=" * 55)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout, Input

tf.random.set_seed(42)

model = Sequential([
    Input(shape=(LOOKBACK, 1)),
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()

# ── Step E: Train ─────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP E: TRAINING (50 epochs, early stopping)")
print("=" * 55)
print("Training... this takes 2-5 minutes\n")

from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=1
)

best_epoch    = np.argmin(history.history["val_loss"]) + 1
best_val_loss = min(history.history["val_loss"])
best_val_mae  = min(history.history["val_mae"])

print(f"\nBest epoch    : {best_epoch}")
print(f"Best val_loss : {best_val_loss:.4f}  (MSE on scaled data)")
print(f"Best val_mae  : {best_val_mae:.4f}   (MAE on scaled data)")

# ── Chart: Training curves ────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

ax1.plot(history.history["loss"],     color=COLORS[0], label="Train Loss")
ax1.plot(history.history["val_loss"], color=COLORS[1], label="Val Loss")
ax1.axvline(x=best_epoch-1, color="white", linestyle=":", linewidth=1)
ax1.set_title("Training vs Validation Loss (MSE)", fontsize=12)
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
ax1.legend()

ax2.plot(history.history["mae"],     color=COLORS[0], label="Train MAE")
ax2.plot(history.history["val_mae"], color=COLORS[1], label="Val MAE")
ax2.axvline(x=best_epoch-1, color="white", linestyle=":", linewidth=1)
ax2.set_title("Training vs Validation MAE", fontsize=12)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("MAE (scaled)")
ax2.legend()

plt.suptitle(f"LSTM Training Curves — Best Epoch: {best_epoch}", fontsize=13)
plt.tight_layout()
plt.savefig("notebooks/charts/13_lstm_training.png", dpi=120)
plt.close()
print("\nChart 13 saved: LSTM Training Curves")

# ── Step F: Predict on test set ───────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP F: FORECAST vs ACTUAL (60-day test)")
print("=" * 55)

# Recursive multi-step prediction
full_scaled = scaler.transform(series.reshape(-1,1)).flatten()
seed_seq    = full_scaled[-(LOOKBACK + 60) : -60]   # 30 days before test

preds_scaled = []
current_seq  = seed_seq.copy()

for _ in range(60):
    x_in        = current_seq[-LOOKBACK:].reshape(1, LOOKBACK, 1)
    pred        = model.predict(x_in, verbose=0)[0, 0]
    preds_scaled.append(pred)
    current_seq = np.append(current_seq, pred)

preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1,1)).flatten()
preds = np.maximum(preds, 0)

from sklearn.metrics import mean_absolute_error, mean_squared_error
actual = test_vals
mae    = mean_absolute_error(actual, preds)
rmse   = np.sqrt(mean_squared_error(actual, preds))
non_zero = actual > 50
mape   = np.mean(np.abs((actual[non_zero] - preds[non_zero]) / actual[non_zero])) * 100

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"MAPE : {mape:.2f}%")

# Chart: LSTM forecast vs actual
fig, ax = plt.subplots(figsize=(14, 5))
train_dates = dates[:-60]
ax.plot(train_dates[-90:], series[-90-60:-60],
        color=COLORS[0], linewidth=1.2, label="Historical (last 90 days)")
ax.plot(test_dates, actual,
        color="white", linewidth=1.5, label="Actual (test)")
ax.plot(test_dates, preds,
        color=COLORS[1], linewidth=1.5, linestyle="--", label="LSTM Forecast")
ax.axvline(x=test_dates[0], color="white", linestyle=":", linewidth=1, alpha=0.6)
ax.set_title(f"LSTM Forecast vs Actual  |  MAE: Rs.{mae:.0f}  |  RMSE: Rs.{rmse:.0f}", fontsize=13)
ax.set_xlabel("Date"); ax.set_ylabel("Daily Sales (Rs.)")
ax.legend()
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("notebooks/charts/14_lstm_forecast.png", dpi=120)
plt.close()
print("\nChart 14 saved: LSTM Forecast vs Actual")

# ── Save model ────────────────────────────────────────────────────────────
model.save("data/processed/lstm_model.keras")
print("Model saved → data/processed/lstm_model.keras")

# ── Final summary ─────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("WEEK 4 LSTM SUMMARY")
print("=" * 55)
print(f"Architecture   : Bidirectional LSTM (64→32→Dense)")
print(f"Lookback       : {LOOKBACK} days")
print(f"Best epoch     : {best_epoch} / 50")
print(f"Total params   : {model.count_params():,}")
print(f"MAE            : Rs. {mae:.2f}")
print(f"RMSE           : Rs. {rmse:.2f}")
print(f"MAPE           : {mape:.2f}%")
print(f"\nCharts saved   : 13_lstm_training, 14_lstm_forecast")
print(f"Model saved    : data/processed/lstm_model.keras")