"""
RetailSense - Training Pipeline
Orchestrates full model training: preprocessing → ARIMA → LSTM → save artifacts.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from datetime import datetime

from src.data_processing.preprocessor import SalesPreprocessor
from src.models.arima_model import ARIMAForecaster
from src.models.lstm_model import LSTMForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


class TrainingPipeline:
    """
    End-to-end training pipeline for RetailSense.
    """

    def __init__(self, data_path: str = "data/raw/supermarket_sales.csv",
                 output_dir: str = "data/processed", test_days: int = 60):
        self.data_path  = data_path
        self.output_dir = Path(output_dir)
        self.test_days  = test_days
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results    = {}

    # ------------------------------------------------------------------
    def run(self, category: str = "All", train_arima: bool = True, train_lstm: bool = True):
        logger.info("=" * 60)
        logger.info(f"RetailSense Training Pipeline | Category: {category}")
        logger.info("=" * 60)

        # 1. Preprocess
        proc  = SalesPreprocessor(self.data_path)
        df    = proc.load_data()
        df    = proc.clean_data(df)
        daily = proc.aggregate_daily(df, category)

        sales_series = daily.set_index("Date")["Total_Sales"]
        train_series = sales_series.iloc[:-self.test_days]
        test_series  = sales_series.iloc[-self.test_days:]

        logger.info(f"Train: {len(train_series)} days | Test: {len(test_series)} days")

        # 2. ARIMA
        if train_arima:
            logger.info("\n--- ARIMA ---")
            arima = ARIMAForecaster(order=(2, 1, 2), seasonal_order=(1, 1, 1, 7))
            arima.check_stationarity(train_series)
            arima.fit(train_series)
            arima_metrics = arima.evaluate(test_series)
            arima.save(str(self.output_dir / "arima_model.pkl"))
            self.results["arima"] = arima_metrics
            logger.info(f"ARIMA → {arima_metrics}")

        # 3. LSTM
        if train_lstm:
            logger.info("\n--- LSTM ---")
            lstm = LSTMForecaster(lookback=30, epochs=50, batch_size=16)
            lstm.fit(train_series.values)
            if lstm.model is not None:
                lstm_metrics = lstm.evaluate(test_series.values, train_series.values)
                lstm.save(str(self.output_dir / "lstm_model.keras"))
                self.results["lstm"] = lstm_metrics
                logger.info(f"LSTM → {lstm_metrics}")

        # 4. Save metrics
        self.results["trained_at"]  = datetime.now().isoformat()
        self.results["category"]    = category
        self.results["train_rows"]  = len(train_series)
        self.results["test_rows"]   = len(test_series)

        metrics_path = self.output_dir / "training_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(self.results, f, indent=2)

        logger.info(f"\n✅ Training complete! Metrics saved → {metrics_path}")
        logger.info(json.dumps(self.results, indent=2))
        return self.results


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run(train_arima=True, train_lstm=False)   # set lstm=True when TF available
