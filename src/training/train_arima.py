"""
ARIMA model trainer for cryptocurrency price prediction.
Statistical time-series model (univariate).
"""

import logging
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from typing import Tuple

from src.training.base_trainer import BaseTrainer

logger = logging.getLogger(__name__)

class ARIMATrainer(BaseTrainer):
    """ARIMA model trainer."""

    def __init__(self, coin_id: int, coin_symbol: str, config: dict = None):
        """
        Initialize ARIMA trainer.

        Args:
            coin_id: Database coin ID
            coin_symbol: Coin ticker (BTC, ETH, etc)
            config: Hyperparameter dict with keys:
                - order: (p, d, q) tuple (default (5, 1, 2))
                - seasonal: Boolean (default False)
        """
        super().__init__(coin_id, coin_symbol, config)

        # Load config or use defaults
        self.order = tuple(self.config.get("order", [5, 1, 2]))
        self.seasonal = self.config.get("seasonal", False)

        self.model = None
        self.train_data = None

        logger.info(
            f"ARIMATrainer initialized for {coin_symbol}: "
            f"order={self.order}, seasonal={self.seasonal}"
        )

    def model_name(self) -> str:
        """Return model type name."""
        return "ARIMA"

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train ARIMA model (univariate time-series).

        ARIMA only uses the target series (close prices), not features.
        X_train is ignored; y_train contains the price series.

        Args:
            X_train: Not used (ARIMA is univariate)
            y_train: Target price series (n_samples,)
        """
        if y_train.size == 0:
            raise ValueError("Cannot train on empty data")

        logger.info(f"Training ARIMA{self.order} on {len(y_train)} samples...")

        try:
            # ARIMA works on univariate series
            self.train_data = y_train

            # Fit ARIMA model
            self.model = ARIMA(y_train, order=self.order)
            fitted_model = self.model.fit()

            # Store fitted model for predictions
            self.model = fitted_model

            logger.info("ARIMA training complete")
            logger.info(f"ARIMA summary:\n{self.model.summary()}")

        except Exception as e:
            logger.error(f"ARIMA training failed: {e}")
            raise

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Make predictions using ARIMA.

        ARIMA produces 1-step ahead forecast for each test point.
        For multiple steps, we use dynamic forecasting.

        Args:
            X_test: Not used (kept for API compatibility)

        Returns:
            Predicted prices (n_samples,)
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        n_steps = len(X_test) if X_test.size > 0 else 1

        try:
            # Use get_forecast for multiple steps
            forecast_result = self.model.get_forecast(steps=n_steps)
            predicted_mean = forecast_result.predicted_mean

            # Handle both Series and ndarray returns
            if hasattr(predicted_mean, 'values'):
                predictions = predicted_mean.values
            else:
                predictions = np.array(predicted_mean)

            logger.info(f"Made {len(predictions)} ARIMA predictions")

            return np.array(predictions, dtype=np.float32)

        except Exception as e:
            logger.error(f"ARIMA prediction failed: {e}")
            raise

    def prepare_features(self, df: pd.DataFrame, feature_cols: list = None, target_col: str = "close") -> Tuple[np.ndarray, np.ndarray]:
        """
        Override prepare_features for ARIMA (univariate only).

        ARIMA doesn't use engineered features, only the price series.

        Args:
            df: Input dataframe
            feature_cols: Ignored for ARIMA
            target_col: Column to use (default 'close')

        Returns:
            (X, y) where X is dummy array, y is price series
        """
        if df.empty:
            logger.error("Cannot prepare features from empty dataframe")
            return np.array([]), np.array([])

        # Fill NaNs
        df_filled = df[[target_col]].ffill().bfill()
        df_filled = df_filled.dropna()

        # ARIMA needs univariate series
        y = df_filled[target_col].values.astype(np.float32)

        # X is just a dummy array (ARIMA ignores it)
        X = np.arange(len(y), dtype=np.float32).reshape(-1, 1)

        logger.info(f"Prepared ARIMA data: series length={len(y)}")

        return X, y
