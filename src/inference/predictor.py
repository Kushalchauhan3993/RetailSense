"""
RetailSense - Predictor
Loads trained models and serves forecasts for the API / dashboard.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import pandas as pd
import json
import joblib
import logging
from pathlib import Path
from datetime import datetime, timedelta

from src.data_processing.preprocessor import SalesPreprocessor

logger = logging.getLogger(__name__)


class RetailPredictor:
    def __init__(self, model_dir="data/processed", data_path="data/raw/supermarket_sales.csv"):
        self.model_dir    = Path(model_dir)
        self.data_path    = data_path
        self.arima_model  = None
        self.daily_series = None
        self._load_models()
        self._load_data()

    def _load_models(self):
        arima_path = self.model_dir / "arima_model.pkl"
        if arima_path.exists():
            try:
                self.arima_model = joblib.load(arima_path)
                logger.info("ARIMA model loaded")
            except Exception as e:
                logger.warning(f"ARIMA load failed: {e}")

    def _load_data(self):
        proc  = SalesPreprocessor(self.data_path)
        df    = proc.load_data()
        df    = proc.clean_data(df)
        daily = proc.aggregate_daily(df, "All")
        self.daily_series = daily.set_index("Date")["Total_Sales"]

    def forecast_arima(self, steps=30):
        if self.arima_model is None:
            return {"error": "ARIMA model not loaded"}
        raw_preds = self.arima_model.forecast(steps=steps)
        preds     = np.maximum(raw_preds, 0)
        last_date = self.daily_series.index[-1]
        dates     = [last_date + timedelta(days=i+1) for i in range(steps)]
        return {
            "model": "ARIMA",
            "forecast_days": steps,
            "start_date": dates[0].strftime("%Y-%m-%d"),
            "end_date":   dates[-1].strftime("%Y-%m-%d"),
            "dates":      [d.strftime("%Y-%m-%d") for d in dates],
            "predictions": [round(float(p), 2) for p in preds],
            "total_predicted_sales": round(float(preds.sum()), 2),
            "avg_daily_sales":       round(float(preds.mean()), 2),
        }

    def get_historical_summary(self):
        s = self.daily_series
        return {
            "total_days":      len(s),
            "date_range":      f"{s.index[0].date()} to {s.index[-1].date()}",
            "total_sales":     round(float(s.sum()), 2),
            "avg_daily_sales": round(float(s.mean()), 2),
            "max_daily_sales": round(float(s.max()), 2),
            "min_daily_sales": round(float(s.min()), 2),
            "last_30d_avg":    round(float(s.iloc[-30:].mean()), 2),
        }

    def get_recent_actuals(self, days=60):
        recent = self.daily_series.iloc[-days:]
        return {
            "dates":  [d.strftime("%Y-%m-%d") for d in recent.index],
            "values": [round(float(v), 2) for v in recent.values],
        }
