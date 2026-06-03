# RetailSense — Sales Demand Forecasting System
### Time Series Specialization

> A production-ready sales forecasting system combining classical (ARIMA/SARIMA) and deep learning (LSTM) models to predict retail demand, served via a REST API and interactive Streamlit dashboard.

---

## Project Overview

| Item | Detail |
|------|--------|
| Domain | Time Series Forecasting |
| Dataset | supermarket_sales.csv (2000 rows, 5 cols) |
| Models | SARIMA (2,1,2)x(1,1,1,7) + Bidirectional LSTM |
| API | Flask REST API (5 endpoints) |
| Dashboard | Streamlit interactive dashboard |
| Deployment | Docker + Docker Compose |
| Tests | 7 unit tests (pytest) — all passing |

---

## Folder Structure

```
RetailSense/
├── data/
│   ├── raw/supermarket_sales.csv       # Input dataset
│   └── processed/                      # Trained models & metrics
├── src/
│   ├── data_processing/preprocessor.py # Feature engineering
│   ├── models/arima_model.py           # SARIMA forecaster
│   ├── models/lstm_model.py            # Bidirectional LSTM
│   ├── training/trainer.py             # End-to-end pipeline
│   ├── inference/predictor.py          # Serving layer
│   └── monitoring/tracker.py          # Request & drift logging
├── api/app.py                          # Flask REST API
├── dashboard/streamlit_app.py          # Visual dashboard
├── tests/test_models.py               # pytest suite
├── Dockerfile                          # Container config
├── docker-compose.yml                 # Multi-service setup
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/RetailSense.git
cd RetailSense
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python src/training/trainer.py
```

### 3. Start the API

```bash
python api/app.py
# API available at http://localhost:5000
```

### 4. Launch the Dashboard

```bash
streamlit run dashboard/streamlit_app.py
# Dashboard at http://localhost:8501
```

### 5. Run with Docker

```bash
docker-compose up --build
# API: http://localhost:5000
# Dashboard: http://localhost:8501
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Service health check |
| GET | /summary | Historical sales summary |
| GET | /actuals?days=60 | Recent actual sales |
| GET | /forecast?steps=30 | ARIMA forecast |
| GET | /metrics | Monitoring statistics |

**Example:**
```bash
curl http://localhost:5000/forecast?steps=30
```

---

## Model Performance (SARIMA on test set — 60 days)

| Metric | ARIMA/SARIMA |
|--------|-------------|
| MAE | 1116.31 |
| RMSE | 1329.10 |
| MAPE | 93.62% |
| AIC | 11187.20 |
| Data Stationarity | ADF p < 0.0001 |

---

## Run Tests

```bash
pytest tests/test_models.py -v
# 7 passed in ~3s
```

---

## Technology Stack

- Python 3.10+
- pandas, numpy, statsmodels
- TensorFlow / Keras (LSTM)
- Flask, Flask-CORS (API)
- Streamlit, Plotly (Dashboard)
- Docker, Docker Compose (Deployment)
- pytest (Testing)

---

## Author

**Kushal Chauhan** 
