"""
RetailSense - Week 1 EDA
Run: python notebooks/eda.py
Generates 6 charts saved to notebooks/charts/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.seasonal import seasonal_decompose
import os

os.makedirs("notebooks/charts", exist_ok=True)
plt.style.use("dark_background")
COLORS = ["#00d4ff", "#ff6b35", "#a8ff78", "#ff9a9e", "#ffecd2"]

# Load & Aggregate
df = pd.read_csv("data/raw/supermarket_sales.csv", parse_dates=["Date"])
df = df.sort_values("Date")

daily = df.groupby("Date")["Sales"].sum().reset_index()
daily.columns = ["Date", "Total_Sales"]

full_range = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
daily = daily.set_index("Date").reindex(full_range, fill_value=0).reset_index()
daily.columns = ["Date", "Total_Sales"]

print(f"Loaded {len(daily)} days of data\n")

# Chart 1: Daily Sales Over Time
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(daily["Date"], daily["Total_Sales"], color=COLORS[0], linewidth=0.8, alpha=0.9)
ax.fill_between(daily["Date"], daily["Total_Sales"], alpha=0.15, color=COLORS[0])
ax.set_title("Daily Total Sales - 2022 to 2023", fontsize=14, pad=12)
ax.set_xlabel("Date")
ax.set_ylabel("Sales (Rs.)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("notebooks/charts/01_daily_sales.png", dpi=120)
plt.close()
print("Chart 1 saved: Daily Sales Over Time")

# Chart 2: Monthly Sales
monthly = daily.copy()
monthly["Month"] = monthly["Date"].dt.to_period("M")
monthly = monthly.groupby("Month")["Total_Sales"].sum().reset_index()
monthly["Month"] = monthly["Month"].astype(str)

fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(monthly["Month"], monthly["Total_Sales"],
       color=COLORS[1], alpha=0.85, edgecolor="white", linewidth=0.4)
ax.set_title("Monthly Total Sales", fontsize=14, pad=12)
ax.set_xlabel("Month")
ax.set_ylabel("Total Sales (Rs.)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("notebooks/charts/02_monthly_sales.png", dpi=120)
plt.close()
print("Chart 2 saved: Monthly Sales")

# Chart 3: Day-of-Week Pattern
daily["DayOfWeek"] = daily["Date"].dt.day_name()
dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow_avg = daily.groupby("DayOfWeek")["Total_Sales"].mean().reindex(dow_order)

fig, ax = plt.subplots(figsize=(9, 4))
bars = ax.bar(dow_avg.index, dow_avg.values, color=COLORS[2], alpha=0.85,
              edgecolor="white", linewidth=0.4)
ax.set_title("Average Sales by Day of Week", fontsize=14, pad=12)
ax.set_ylabel("Avg Sales (Rs.)")
for bar in bars[-2:]:
    bar.set_color(COLORS[0])
plt.tight_layout()
plt.savefig("notebooks/charts/03_day_of_week.png", dpi=120)
plt.close()
print("Chart 3 saved: Day-of-Week Pattern")

# Chart 4: Category Breakdown
cat_sales = df.groupby("Product_Category")["Sales"].sum().sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(cat_sales.index, cat_sales.values, color=COLORS[3], alpha=0.85,
        edgecolor="white", linewidth=0.4)
ax.set_title("Total Sales by Product Category", fontsize=14, pad=12)
ax.set_xlabel("Total Sales (Rs.)")
plt.tight_layout()
plt.savefig("notebooks/charts/04_category_sales.png", dpi=120)
plt.close()
print("Chart 4 saved: Category Breakdown")

# Chart 5: Rolling Average (Trend)
daily["Rolling_7"]  = daily["Total_Sales"].rolling(7).mean()
daily["Rolling_30"] = daily["Total_Sales"].rolling(30).mean()

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(daily["Date"], daily["Total_Sales"], color="gray",    alpha=0.4, linewidth=0.7, label="Daily")
ax.plot(daily["Date"], daily["Rolling_7"],  color=COLORS[0], linewidth=1.5, label="7-day avg")
ax.plot(daily["Date"], daily["Rolling_30"], color=COLORS[1], linewidth=2.0, label="30-day avg")
ax.set_title("Sales Trend - Rolling Averages", fontsize=14, pad=12)
ax.set_xlabel("Date")
ax.set_ylabel("Sales (Rs.)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("notebooks/charts/05_rolling_average.png", dpi=120)
plt.close()
print("Chart 5 saved: Rolling Average Trend")

# Chart 6: Seasonal Decomposition
series = daily.set_index("Date")["Total_Sales"]
series_clean = series.replace(0, series[series > 0].mean())

result = seasonal_decompose(series_clean, model="additive", period=7)

fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(14, 10))
ax1.plot(result.observed,  color=COLORS[0])
ax1.set_title("Observed",  fontsize=11)
ax2.plot(result.trend,     color=COLORS[1])
ax2.set_title("Trend",     fontsize=11)
ax3.plot(result.seasonal,  color=COLORS[2])
ax3.set_title("Seasonality (Weekly)", fontsize=11)
ax4.plot(result.resid,     color=COLORS[3])
ax4.set_title("Residual (Noise)", fontsize=11)
for ax in [ax1, ax2, ax3, ax4]:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.suptitle("Seasonal Decomposition of Daily Sales", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("notebooks/charts/06_decomposition.png", dpi=120, bbox_inches="tight")
plt.close()
print("Chart 6 saved: Seasonal Decomposition")

# Summary
print("\n" + "="*50)
print("WEEK 1 EDA SUMMARY")
print("="*50)
print(f"Total transactions : {len(df):,}")
print(f"Date range         : {df['Date'].min().date()} to {df['Date'].max().date()}")
print(f"Total revenue      : Rs. {df['Sales'].sum():,.2f}")
print(f"Avg daily sales    : Rs. {daily['Total_Sales'].mean():,.2f}")
print(f"Peak day sales     : Rs. {daily['Total_Sales'].max():,.2f}")
print(f"Best category      : {cat_sales.idxmax()}")
print(f"\nAll 6 charts saved to notebooks/charts/")