"""
RetailSense - ARIMA Model
Classical time series forecasting with ARIMA / SARIMA.
"""

import pandas as pd
import numpy as np
import warnings
import logging
import joblib
from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class ARIMAForecaster:
    """
    ARIMA / SARIMA model for daily sales forecasting.
    """

    def __init__(self, order=(2, 1, 2), seasonal_order=(1, 1, 1, 7)):
        self.order          = order
        self.seasonal_order = seasonal_order
        self.model_fit      = None
        self.model_type     = "SARIMA"

    # ------------------------------------------------------------------
    def check_stationarity(self, series: pd.Series) -> dict:
        result  = adfuller(series.dropna())
        is_stat = result[1] <= 0.05
        logger.info(f"ADF p-value: {result[1]:.4f} | Stationary: {is_stat}")
        return {"adf_statistic": result[0], "p_value": result[1], "is_stationary": is_stat}

    # ------------------------------------------------------------------
    def fit(self, train_series: pd.Series) -> None:
        logger.info(f"Fitting {self.model_type} {self.order} x {self.seasonal_order}...")
        try:
            model = SARIMAX(
                train_series,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.model_fit = model.fit(disp=False)
            logger.info(f"SARIMA fitted | AIC: {self.model_fit.aic:.2f}")
        except Exception as e:
            logger.warning(f"SARIMA failed ({e}), falling back to ARIMA...")
            self.model_type = "ARIMA"
            model = ARIMA(train_series, order=self.order)
            self.model_fit = model.fit()
            logger.info("ARIMA fitted as fallback")

    # ------------------------------------------------------------------
    def predict(self, steps: int = 30) -> np.ndarray:
        if self.model_fit is None:
            raise ValueError("Model not fitted. Call .fit() first.")
        forecast = self.model_fit.forecast(steps=steps)
        forecast = np.maximum(forecast, 0)          # no negative sales
        return forecast

    # ------------------------------------------------------------------
    def evaluate(self, test_series: pd.Series) -> dict:
        preds = self.predict(steps=len(test_series))
        actual = test_series.values
        mae   = mean_absolute_error(actual, preds)
        rmse  = np.sqrt(mean_squared_error(actual, preds))
        non_zero = actual > 50
        mape  = np.mean(np.abs((actual[non_zero] - preds[non_zero]) / actual[non_zero])) * 100 if non_zero.any() else 0
        metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2)}
        logger.info(f"ARIMA Metrics → {metrics}")
        return metrics

    # ------------------------------------------------------------------
    def save(self, path: str = "data/processed/arima_model.pkl") -> None:
        joblib.dump(self.model_fit, path)
        logger.info(f"Model saved → {path}")

    def load(self, path: str = "data/processed/arima_model.pkl") -> None:
        self.model_fit = joblib.load(path)
        logger.info(f"Model loaded ← {path}")


if __name__ == "__main__":
    import pandas as pd
    df    = pd.read_csv("data/raw/supermarket_sales.csv", parse_dates=["Date"])
    daily = df.groupby("Date")["Sales"].sum().sort_index()
    train, test = daily[:-30], daily[-30:]

    model = ARIMAForecaster()
    model.check_stationarity(train)
    model.fit(train)
    print(model.evaluate(test))
