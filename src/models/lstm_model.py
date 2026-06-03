"""
RetailSense - LSTM Neural Network Model
Deep learning model for time series sales forecasting.
"""

import numpy as np
import logging
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

logger = logging.getLogger(__name__)


def build_lstm_model(lookback: int = 30, units_1: int = 64, units_2: int = 32, dropout: float = 0.2):
    """
    Bidirectional LSTM for time series forecasting.
    Architecture:
        Input(lookback, 1)
        → Bidirectional LSTM(units_1) + Dropout
        → LSTM(units_2) + Dropout
        → Dense(16, relu)
        → Dense(1, linear)
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            LSTM, Bidirectional, Dense, Dropout, Input
        )

        model = Sequential([
            Input(shape=(lookback, 1)),
            Bidirectional(LSTM(units_1, return_sequences=True)),
            Dropout(dropout),
            LSTM(units_2),
            Dropout(dropout),
            Dense(16, activation="relu"),
            Dense(1)
        ])

        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        logger.info(f"LSTM built | Params: {model.count_params():,}")
        return model

    except ImportError:
        logger.warning("TensorFlow not available — returning None")
        return None


class LSTMForecaster:
    """
    Wraps LSTM training, evaluation, and forecasting.
    """

    def __init__(self, lookback: int = 30, epochs: int = 50, batch_size: int = 32):
        self.lookback   = lookback
        self.epochs     = epochs
        self.batch_size = batch_size
        self.model      = None
        self.scaler     = None
        self.history    = None

    # ------------------------------------------------------------------
    def _scale(self, data: np.ndarray):
        from sklearn.preprocessing import MinMaxScaler
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        scaled = self.scaler.fit_transform(data.reshape(-1, 1))
        return scaled

    def _make_sequences(self, scaled: np.ndarray):
        X, y = [], []
        for i in range(self.lookback, len(scaled)):
            X.append(scaled[i - self.lookback: i, 0])
            y.append(scaled[i, 0])
        return np.array(X)[..., np.newaxis], np.array(y)

    # ------------------------------------------------------------------
    def fit(self, train_series: np.ndarray) -> None:
        logger.info(f"Training LSTM | lookback={self.lookback}, epochs={self.epochs}")
        scaled     = self._scale(train_series)
        X, y       = self._make_sequences(scaled)
        self.model = build_lstm_model(lookback=self.lookback)

        if self.model is None:
            logger.error("Cannot train — TensorFlow unavailable")
            return

        try:
            from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
            callbacks = [
                EarlyStopping(patience=10, restore_best_weights=True, monitor="val_loss"),
                ModelCheckpoint("data/processed/lstm_best.keras", save_best_only=True, monitor="val_loss"),
            ]
            self.history = self.model.fit(
                X, y,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.15,
                callbacks=callbacks,
                verbose=0,
            )
            best_val_loss = min(self.history.history["val_loss"])
            best_val_mae  = min(self.history.history["val_mae"])
            logger.info(f"Training done | Best val_loss={best_val_loss:.4f} | val_mae={best_val_mae:.4f}")
        except Exception as e:
            logger.error(f"Training failed: {e}")

    # ------------------------------------------------------------------
    def predict(self, last_sequence: np.ndarray, steps: int = 30) -> np.ndarray:
        """Recursive multi-step forecast."""
        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained.")

        seq = self.scaler.transform(last_sequence.reshape(-1, 1)).flatten()
        preds = []

        for _ in range(steps):
            x_in = seq[-self.lookback:].reshape(1, self.lookback, 1)
            pred_scaled = self.model.predict(x_in, verbose=0)[0, 0]
            preds.append(pred_scaled)
            seq = np.append(seq, pred_scaled)

        preds_array = np.array(preds).reshape(-1, 1)
        return self.scaler.inverse_transform(preds_array).flatten()

    # ------------------------------------------------------------------
    def evaluate(self, test_series: np.ndarray, train_series: np.ndarray) -> dict:
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        preds  = self.predict(train_series, steps=len(test_series))
        actual = test_series
        mae    = mean_absolute_error(actual, preds)
        rmse   = np.sqrt(mean_squared_error(actual, preds))
        mape   = np.mean(np.abs((actual - preds) / (actual + 1e-9))) * 100
        metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2)}
        logger.info(f"LSTM Metrics → {metrics}")
        return metrics

    # ------------------------------------------------------------------
    def save(self, path: str = "data/processed/lstm_model.keras") -> None:
        if self.model:
            self.model.save(path)
            logger.info(f"LSTM saved → {path}")

    def load(self, path: str = "data/processed/lstm_model.keras") -> None:
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(path)
            logger.info(f"LSTM loaded ← {path}")
        except Exception as e:
            logger.error(f"Load failed: {e}")
