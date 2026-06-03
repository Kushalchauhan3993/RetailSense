"""
RetailSense - Week 2: Preprocessing Deep Dive
Run: python notebooks/week2_preprocessing.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath("."))   # so Python finds the src/ folder

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.data_processing.preprocessor import SalesPreprocessor

os.makedirs("notebooks/charts", exist_ok=True)
plt.style.use("dark_background")
COLORS = ["#00d4ff", "#ff6b35", "#a8ff78", "#ff9a9e"]

proc = SalesPreprocessor("data/raw/supermarket_sales.csv")

# ── Step A: Load raw data ──────────────────────────────────────────────────
print("=" * 55)
print("STEP A: RAW DATA")
print("=" * 55)
df_raw = proc.load_data()
print(df_raw.head(5).to_string())
print(f"\nShape: {df_raw.shape}")

# ── Step B: Clean data ─────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP B: AFTER CLEANING")
print("=" * 55)
df_clean = proc.clean_data(df_raw)
print(f"Rows before: {len(df_raw)}  →  After: {len(df_clean)}")
print(f"Nulls remaining: {df_clean.isnull().sum().sum()}")
print(f"Negative sales:  {(df_clean['Sales'] <= 0).sum()}")

# ── Step C: Aggregate daily ────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP C: DAILY AGGREGATION")
print("=" * 55)
daily = proc.aggregate_daily(df_clean)
print(daily.head(10).to_string())
print(f"\nTotal days: {len(daily)}")
print(f"Zero-sales days: {(daily['Total_Sales'] == 0).sum()}")

# ── Step D: Feature engineering ───────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP D: FEATURE ENGINEERING")
print("=" * 55)
featured = proc.add_time_features(daily)
print("New columns added:")
new_cols = [c for c in featured.columns if c not in ["Date","Total_Sales","Total_Quantity","Transactions"]]
for col in new_cols:
    print(f"  {col:20s}  sample: {featured[col].iloc[35]:.2f}")

# ── Step E: Train / Test split ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP E: TRAIN / TEST SPLIT")
print("=" * 55)
train, test = proc.get_train_test_split(featured, test_days=60)
print(f"Train: {len(train)} rows  |  {train['Date'].min().date()} → {train['Date'].max().date()}")
print(f"Test : {len(test)}  rows  |  {test['Date'].min().date()} → {test['Date'].max().date()}")
print(f"\nTrain avg sales: Rs. {train['Total_Sales'].mean():,.2f}")
print(f"Test  avg sales: Rs. {test['Total_Sales'].mean():,.2f}")

# ── Chart 1: Before vs After — missing date fill ──────────────────────────
daily_raw = df_clean.groupby("Date")["Sales"].sum().reset_index()
daily_raw.columns = ["Date","Total_Sales"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6))

ax1.plot(daily_raw["Date"], daily_raw["Total_Sales"], color=COLORS[0], linewidth=0.8)
ax1.set_title("Before: Raw aggregation (gaps possible)", fontsize=12)
ax1.set_ylabel("Sales (Rs.)")

ax2.plot(daily["Date"], daily["Total_Sales"], color=COLORS[1], linewidth=0.8)
ax2.set_title("After: Full date range reindexed (no gaps)", fontsize=12)
ax2.set_ylabel("Sales (Rs.)")

for ax in [ax1, ax2]:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

plt.suptitle("Effect of Date Reindexing", fontsize=13)
plt.tight_layout()
plt.savefig("notebooks/charts/07_reindex_effect.png", dpi=120)
plt.close()
print("\nChart 7 saved: Reindex Effect")

# ── Chart 2: Lag features vs actual ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4))
sample = featured.iloc[35:95]   # 60-day window
ax.plot(sample["Date"], sample["Total_Sales"], color=COLORS[0], linewidth=1.5, label="Actual Sales")
ax.plot(sample["Date"], sample["Lag_7"],       color=COLORS[1], linewidth=1.2, linestyle="--", label="Lag 7 (last week)")
ax.plot(sample["Date"], sample["Lag_30"],      color=COLORS[2], linewidth=1.2, linestyle=":",  label="Lag 30 (last month)")
ax.set_title("Actual Sales vs Lag Features", fontsize=13)
ax.set_xlabel("Date")
ax.set_ylabel("Sales (Rs.)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
plt.tight_layout()
plt.savefig("notebooks/charts/08_lag_features.png", dpi=120)
plt.close()
print("Chart 8 saved: Lag Features")

# ── Chart 3: Train / Test split visualization ──────────────────────────────
series = featured.set_index("Date")["Total_Sales"]
train_s = series.iloc[:-60]
test_s  = series.iloc[-60:]

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(train_s.index, train_s.values, color=COLORS[0], linewidth=1.0, label=f"Train ({len(train_s)} days)")
ax.plot(test_s.index,  test_s.values,  color=COLORS[1], linewidth=1.5, label=f"Test ({len(test_s)} days)")
ax.axvline(x=test_s.index[0], color="white", linestyle="--", linewidth=1.2, alpha=0.7)
ax.text(test_s.index[0], ax.get_ylim()[1]*0.9, " ← Train | Test →", color="white", fontsize=10)
ax.set_title("Train / Test Split (Chronological)", fontsize=13)
ax.set_xlabel("Date")
ax.set_ylabel("Sales (Rs.)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("notebooks/charts/09_train_test_split.png", dpi=120)
plt.close()
print("Chart 9 saved: Train/Test Split")

# ── Save processed data ────────────────────────────────────────────────────
featured.to_csv("data/processed/daily_featured.csv", index=False)
print("\nProcessed data saved → data/processed/daily_featured.csv")

# ── Final summary ──────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("WEEK 2 PREPROCESSING SUMMARY")
print("=" * 55)
print(f"Raw transactions     : {len(df_raw):,}")
print(f"After cleaning       : {len(df_clean):,}")
print(f"Daily rows           : {len(daily):,}")
print(f"Features engineered  : {len(new_cols)}")
print(f"Train days           : {len(train)}")
print(f"Test days            : {len(test)}")
print(f"Final dataset shape  : {featured.shape}")
print(f"\nAll charts saved to notebooks/charts/")
print(f"Processed CSV saved to data/processed/")