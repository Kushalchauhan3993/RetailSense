"""
RetailSense - Streamlit Dashboard
Interactive visual dashboard for sales forecasting and monitoring.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import timedelta

st.set_page_config(page_title="RetailSense", page_icon="📈", layout="wide")

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background: #0f1117; color: #e8e8e8; }
    .metric-card {
        background: #1e2130; border-radius: 10px;
        padding: 1rem; text-align: center; border-left: 4px solid #00d4ff;
    }
    h1 { color: #00d4ff; }
    .stSelectbox label, .stSlider label { color: #aaa; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📈 RetailSense — Sales Demand Forecasting")
st.caption("Time Series AI • ARIMA + LSTM • Retail Demand Forecasting")
st.markdown("---")

# ── Load Data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    path = os.path.join(base, "data", "raw", "supermarket_sales.csv")
    df   = pd.read_csv(path, parse_dates=["Date"])
    df   = df.sort_values("Date")
    return df

@st.cache_data
def get_daily(df, category="All", branch="All"):
    filtered = df.copy()
    if category != "All":
        filtered = filtered[filtered["Product_Category"] == category]
    if branch != "All":
        filtered = filtered[filtered["Branch"] == branch]
    daily = filtered.groupby("Date")["Sales"].sum().reset_index()
    full  = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
    daily = daily.set_index("Date").reindex(full, fill_value=0).reset_index()
    daily.columns = ["Date", "Total_Sales"]
    return daily

df = load_data()
categories = ["All"] + sorted(df["Product_Category"].unique().tolist())
branches   = ["All"] + sorted(df["Branch"].unique().tolist())

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Controls")
    sel_cat    = st.selectbox("Product Category", categories)
    sel_branch = st.selectbox("Branch", branches)
    fc_days    = st.slider("Forecast Days", 7, 90, 30)
    show_ci    = st.checkbox("Show Confidence Interval", value=True)
    st.markdown("---")
    st.markdown("**Model Info**")
    st.info("ARIMA (2,1,2) x (1,1,1,7)")
    st.success("LSTM: Bidirectional (64→32)")

daily = get_daily(df, sel_cat, sel_branch)

# ── KPI Row ────────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Sales", f"₹{daily['Total_Sales'].sum():,.0f}")
with col2:
    st.metric("Avg Daily", f"₹{daily['Total_Sales'].mean():,.0f}")
with col3:
    st.metric("Peak Day", f"₹{daily['Total_Sales'].max():,.0f}")
with col4:
    last7  = daily["Total_Sales"].iloc[-7:].mean()
    prev7  = daily["Total_Sales"].iloc[-14:-7].mean()
    delta  = round((last7 - prev7) / (prev7+1) * 100, 1)
    st.metric("Last 7d Avg", f"₹{last7:,.0f}", delta=f"{delta}%")

st.markdown("---")

# ── ARIMA Forecast ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Fitting ARIMA model...")
def run_arima(daily_values, fc_days):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings; warnings.filterwarnings("ignore")
    series = pd.Series(daily_values)
    try:
        model = SARIMAX(series, order=(2,1,2), seasonal_order=(1,1,1,7),
                        enforce_stationarity=False, enforce_invertibility=False)
        fit   = model.fit(disp=False)
        fc    = fit.get_forecast(steps=fc_days)
        return fc.predicted_mean.values, fc.conf_int().values
    except:
        model = model = SARIMAX(series, order=(1,1,1), enforce_stationarity=False)
        fit   = model.fit(disp=False)
        fc    = fit.get_forecast(steps=fc_days)
        return fc.predicted_mean.values, fc.conf_int().values

fc_values, fc_ci = run_arima(daily["Total_Sales"].values.tolist(), fc_days)
fc_values = np.maximum(fc_values, 0)

last_date = daily["Date"].iloc[-1]
fc_dates  = [last_date + timedelta(days=i+1) for i in range(fc_days)]

# Main forecast chart
st.subheader("📊 Sales Forecast")
fig = go.Figure()

# Historical
fig.add_trace(go.Scatter(x=daily["Date"].iloc[-90:], y=daily["Total_Sales"].iloc[-90:],
    mode="lines", name="Actual Sales",
    line=dict(color="#00d4ff", width=2)))

# Forecast
fig.add_trace(go.Scatter(x=fc_dates, y=fc_values,
    mode="lines", name="Forecast",
    line=dict(color="#ff6b35", width=2, dash="dot")))

# CI band
if show_ci:
    fig.add_trace(go.Scatter(
        x=fc_dates + fc_dates[::-1],
        y=list(np.maximum(fc_ci[:,1], 0)) + list(np.maximum(fc_ci[:,0], 0))[::-1],
        fill="toself", fillcolor="rgba(255,107,53,0.15)",
        line=dict(color="rgba(255,255,255,0)"), name="95% CI"))

fig.update_layout(
    template="plotly_dark", height=420,
    xaxis_title="Date", yaxis_title="Daily Sales (₹)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=40, r=20, t=30, b=40))
st.plotly_chart(fig, use_container_width=True)

# Forecast table
col_a, col_b = st.columns([2,1])
with col_a:
    st.subheader("📅 Forecast Table (Next 30 days)")
    fc_df = pd.DataFrame({"Date": fc_dates[:30], "Predicted Sales": [round(v,2) for v in fc_values[:30]],
                           "Lower CI": [round(max(v,0),2) for v in fc_ci[:,0][:30]],
                           "Upper CI": [round(v,2) for v in fc_ci[:,1][:30]]})
    st.dataframe(fc_df, use_container_width=True)

with col_b:
    st.subheader("📈 Forecast Summary")
    st.metric("30-Day Total (Est.)", f"₹{fc_values[:30].sum():,.0f}")
    st.metric("Daily Average (Est.)", f"₹{fc_values[:30].mean():,.0f}")
    st.metric("Peak Forecast Day", fc_dates[fc_values.argmax()].strftime("%b %d"))

st.markdown("---")

# ── Category Breakdown ─────────────────────────────────────────────────────────
st.subheader("🛒 Sales by Category")
cat_sales = df.groupby("Product_Category")["Sales"].sum().sort_values(ascending=False)
fig2 = px.bar(x=cat_sales.index, y=cat_sales.values,
              color=cat_sales.values, color_continuous_scale="Blues",
              labels={"x": "Category", "y": "Total Sales (₹)"},
              template="plotly_dark")
fig2.update_layout(height=320, showlegend=False, margin=dict(t=20, b=40))
st.plotly_chart(fig2, use_container_width=True)

# ── Heatmap ───────────────────────────────────────────────────────────────────
st.subheader("🗓️ Sales Heatmap (Day vs Month)")
tmp = daily.copy()
tmp["Month"]     = tmp["Date"].dt.month_name()
tmp["DayOfWeek"] = tmp["Date"].dt.day_name()
pivot = tmp.pivot_table(values="Total_Sales", index="DayOfWeek", columns="Month", aggfunc="mean")
day_order   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
month_order = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]
pivot = pivot.reindex([d for d in day_order if d in pivot.index])
pivot = pivot.reindex(columns=[m for m in month_order if m in pivot.columns])

fig3 = px.imshow(pivot, color_continuous_scale="Blues", template="plotly_dark",
                 labels={"color": "Avg Sales"})
fig3.update_layout(height=320, margin=dict(t=20, b=40))
st.plotly_chart(fig3, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("RetailSense v1.0 | Built with ARIMA + LSTM + Streamlit")
