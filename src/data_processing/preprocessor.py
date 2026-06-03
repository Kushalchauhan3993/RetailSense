"""
RetailSense - Data Preprocessor
Handles loading, cleaning, feature engineering for time series forecasting.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


class SalesPreprocessor:
    """
    Preprocesses supermarket sales data for time series forecasting.
    """

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.df_raw = None
        self.df_daily = None

    # ------------------------------------------------------------------
    def load_data(self) -> pd.DataFrame:
        logger.info(f"Loading data from {self.data_path}")
        df = pd.read_csv(self.data_path, parse_dates=["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        logger.info(f"Loaded {len(df)} rows | Columns: {list(df.columns)}")
        self.df_raw = df
        return df

    # ------------------------------------------------------------------
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning data...")
        initial_len = len(df)
        df = df.dropna()
        df = df[df["Sales"] > 0]
        df = df[df["Quantity"] > 0]
        df = df.drop_duplicates()
        logger.info(f"Removed {initial_len - len(df)} bad rows | Remaining: {len(df)}")
        return df

    # ------------------------------------------------------------------
    def aggregate_daily(self, df: pd.DataFrame, category: str = None) -> pd.DataFrame:
        """Aggregate to daily total sales (optionally filter by category)."""
        if category and category != "All":
            df = df[df["Product_Category"] == category]
            logger.info(f"Filtered to category: {category}")

        daily = (
            df.groupby("Date")
            .agg(Total_Sales=("Sales", "sum"), Total_Quantity=("Quantity", "sum"), Transactions=("Sales", "count"))
            .reset_index()
        )

        # Fill missing dates with 0
        full_range = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
        daily = daily.set_index("Date").reindex(full_range, fill_value=0).reset_index()
        daily.rename(columns={"index": "Date"}, inplace=True)

        self.df_daily = daily
        logger.info(f"Daily aggregation complete: {len(daily)} days")
        return daily

    # ------------------------------------------------------------------
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add calendar and lag features for ML models."""
        logger.info("Engineering time features...")
        df = df.copy()

        df["DayOfWeek"]  = df["Date"].dt.dayofweek
        df["Month"]      = df["Date"].dt.month
        df["Quarter"]    = df["Date"].dt.quarter
        df["Year"]       = df["Date"].dt.year
        df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
        df["IsWeekend"]  = (df["DayOfWeek"] >= 5).astype(int)
        df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype(int)

        # Lag features
        for lag in [7, 14, 21, 30]:
            df[f"Lag_{lag}"] = df["Total_Sales"].shift(lag)

        # Rolling statistics
        for window in [7, 14, 30]:
            df[f"Rolling_Mean_{window}"] = df["Total_Sales"].rolling(window).mean()
            df[f"Rolling_Std_{window}"]  = df["Total_Sales"].rolling(window).std()

        df = df.dropna().reset_index(drop=True)
        logger.info(f"Features added. Final shape: {df.shape}")
        return df

    # ------------------------------------------------------------------
    def get_train_test_split(self, df: pd.DataFrame, test_days: int = 60):
        """Split data keeping last test_days rows for evaluation."""
        train = df.iloc[:-test_days].copy()
        test  = df.iloc[-test_days:].copy()
        logger.info(f"Train: {len(train)} rows | Test: {len(test)} rows")
        return train, test

    # ------------------------------------------------------------------
    def prepare_lstm_sequences(self, series: np.ndarray, lookback: int = 30):
        """Convert time series to (X, y) sequences for LSTM."""
        X, y = [], []
        for i in range(lookback, len(series)):
            X.append(series[i - lookback : i])
            y.append(series[i])
        return np.array(X), np.array(y)

    # ------------------------------------------------------------------
    def run_pipeline(self, category: str = "All") -> pd.DataFrame:
        """Full preprocessing pipeline in one call."""
        df = self.load_data()
        df = self.clean_data(df)
        daily = self.aggregate_daily(df, category)
        featured = self.add_time_features(daily)
        return featured


if __name__ == "__main__":
    proc = SalesPreprocessor("data/raw/supermarket_sales.csv")
    result = proc.run_pipeline()
    print(result.tail(5).to_string())
    print(f"\nShape: {result.shape}")
