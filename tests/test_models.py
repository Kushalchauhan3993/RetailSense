"""
RetailSense - Test Suite
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import pandas as pd
import numpy as np
from src.data_processing.preprocessor import SalesPreprocessor
from src.models.arima_model import ARIMAForecaster

DATA_PATH = "data/raw/supermarket_sales.csv"

class TestPreprocessor:
    def setup_method(self):
        self.proc = SalesPreprocessor(DATA_PATH)

    def test_load_data(self):
        df = self.proc.load_data()
        assert not df.empty, "DataFrame should not be empty"
        assert "Date" in df.columns
        assert "Sales" in df.columns
        assert len(df) == 2000

    def test_clean_data(self):
        df    = self.proc.load_data()
        clean = self.proc.clean_data(df)
        assert clean["Sales"].min() > 0, "No negative sales after cleaning"
        assert clean.isnull().sum().sum() == 0, "No null values"

    def test_aggregate_daily(self):
        df    = self.proc.load_data()
        df    = self.proc.clean_data(df)
        daily = self.proc.aggregate_daily(df)
        assert "Total_Sales" in daily.columns
        assert daily["Total_Sales"].min() >= 0

    def test_time_features(self):
        df    = self.proc.load_data()
        df    = self.proc.clean_data(df)
        daily = self.proc.aggregate_daily(df)
        feat  = self.proc.add_time_features(daily)
        assert "DayOfWeek" in feat.columns
        assert "IsWeekend" in feat.columns
        assert "Lag_7" in feat.columns


class TestARIMAModel:
    def setup_method(self):
        proc  = SalesPreprocessor(DATA_PATH)
        df    = proc.load_data()
        df    = proc.clean_data(df)
        daily = proc.aggregate_daily(df)
        series = daily.set_index("Date")["Total_Sales"]
        self.train = series.iloc[:-30]
        self.test  = series.iloc[-30:]

    def test_stationarity_check(self):
        model  = ARIMAForecaster()
        result = model.check_stationarity(self.train)
        assert "p_value" in result
        assert "is_stationary" in result

    def test_fit_and_predict(self):
        model = ARIMAForecaster(order=(1,1,1), seasonal_order=(1,1,1,7))
        model.fit(self.train)
        preds = model.predict(steps=30)
        assert len(preds) == 30
        assert all(p >= 0 for p in preds), "No negative predictions"

    def test_evaluate_metrics(self):
        model = ARIMAForecaster(order=(1,1,1), seasonal_order=(1,1,1,7))
        model.fit(self.train)
        metrics = model.evaluate(self.test)
        assert "MAE" in metrics
        assert "RMSE" in metrics
        assert "MAPE" in metrics
        assert metrics["MAE"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
