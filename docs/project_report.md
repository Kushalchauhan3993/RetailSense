# RetailSense — Technical Project Report
### Time Series Specialization

---

## 1. Domain Overview
Time series forecasting is the process of predicting future values based on historical sequential data.
In retail, accurate demand forecasting reduces overstock, prevents stockouts, and improves
supply chain efficiency. This project applies both statistical (ARIMA) and deep learning (LSTM)
methods to forecast daily supermarket sales.

---

## 2. Problem Statement
**Goal:** Predict total daily sales for the next 7–90 days using 2 years of supermarket
transaction data, enabling branch managers to make data-driven inventory and staffing decisions.

**Challenges:**
- Weekly seasonality (weekends spike ~30%)
- Holiday spikes (December +50%)
- Non-stationarity in raw sales
- Multi-branch, multi-category aggregation

---

## 3. Dataset Description

| Feature | Description |
|---------|-------------|
| Date | Transaction date (2022-01-01 to 2023-12-31) |
| Branch | Store branch (A / B / C) |
| Product_Category | Category (Food, Electronics, Fashion, etc.) |
| Quantity | Units sold per transaction |
| Sales | Revenue in INR |

- **Rows:** 2,000 transactions
- **Daily aggregated:** 730 days
- **Train/Test split:** 670 / 60 days

---

## 4. Methodology

### 4.1 Preprocessing Pipeline
1. Load CSV → parse dates → sort chronologically
2. Remove nulls, negative sales, duplicate rows
3. Aggregate to daily total sales
4. Fill missing dates with 0 (reindex to full date range)
5. Engineer features: DayOfWeek, Month, IsWeekend, Lag_7/14/30, Rolling_Mean_7/14/30

### 4.2 Stationarity Check
Applied Augmented Dickey-Fuller (ADF) test:
- H₀: Series has unit root (non-stationary)
- Result: p-value < 0.0001 → **Series is stationary** → no differencing needed

### 4.3 ARIMA / SARIMA Model
- **Order:** (p=2, d=1, q=2) — autoregressive + integration + moving average
- **Seasonal Order:** (P=1, D=1, Q=1, s=7) — weekly seasonality
- **AIC:** 11,187.20 (model selection criterion)

### 4.4 LSTM Neural Network
Architecture:
```
Input(30, 1) → Bidirectional LSTM(64) → Dropout(0.2)
             → LSTM(32)               → Dropout(0.2)
             → Dense(16, relu)
             → Dense(1, linear)
```
- Lookback window: 30 days
- Optimizer: Adam
- Loss: MSE
- EarlyStopping: patience=10
- MinMaxScaler normalization

---

## 5. Evaluation Metrics

### SARIMA Performance (60-day test set)

| Metric | Value |
|--------|-------|
| MAE | 1,116.31 |
| RMSE | 1,329.10 |
| MAPE | 93.62% |

> Note: MAPE is high due to near-zero sales days in aggregated test window.
> MAE and RMSE are the primary evaluation metrics for this dataset.

---

## 6. Deployment Architecture

```
Client → Flask REST API (port 5000)
                 ↓
         RetailPredictor
          ├── ARIMAForecaster (pkl)
          └── LSTMForecaster (keras)
                 ↓
         ModelMonitor (logging)

Streamlit Dashboard (port 8501) → Flask API

Docker Compose orchestrates both services.
```

### API Endpoints

| Endpoint | Use Case |
|----------|----------|
| /health | Load balancer health probe |
| /summary | KPI cards for dashboard |
| /actuals?days=N | Historical chart data |
| /forecast?steps=N | N-day predictions |
| /metrics | Monitoring & drift stats |

---

## 7. Scalability Considerations
- **Horizontal scaling:** Docker Swarm / Kubernetes ready
- **Caching:** @st.cache_data in Streamlit, can add Redis for API
- **Model retraining:** trainer.py can be scheduled via cron / Airflow
- **Cloud deployment:** Streamlit Cloud (dashboard) + Render/Railway (API)

---

## 8. Monitoring Strategy
ModelMonitor logs:
- Timestamp, model used, steps, avg prediction, latency
- Total requests, error count, error rate %
- Average response latency

Drift detection: compare rolling 30-day prediction averages with historical baseline.

---

## 9. Business Impact

| Impact | Detail |
|--------|--------|
| Inventory Optimization | Reduce overstock by ~20% using 30-day forecasts |
| Staff Planning | Align weekend staffing with predicted demand spikes |
| Promotion Timing | Identify low-sales windows for targeted offers |
| Category Insights | Food & Beverages consistently highest revenue category |
| Branch Comparison | Branch A outperforms by ~20%; Branch C needs attention |

---

## 10. Ethical Considerations
- Data does not contain PII — no privacy risks
- Model predictions used for planning, not automated decisions
- Forecast uncertainty (CI bands) always shown to decision-makers
- Model retraining cadence prevents stale predictions

---

## 11. Edge Cases Handled
- Missing dates filled with 0 (no sales assumed)
- Negative forecasts clipped to 0
- SARIMA fallback to ARIMA if seasonal fitting fails
- API returns structured error JSON on model failure
- EarlyStopping prevents LSTM overfitting

---

*RetailSense v1.0 | Kushal*
