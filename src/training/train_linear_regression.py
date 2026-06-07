"""Linear Regression trainer for cryptocurrency price prediction."""

import logging

import numpy as np
from sklearn.linear_model import LinearRegression

from src.training.base_trainer import BaseTrainer

logger = logging.getLogger(__name__)


class LinearRegressionTrainer(BaseTrainer):
    """Simple regression baseline trainer."""

    def __init__(self, coin_id: int, coin_symbol: str, config: dict = None):
        super().__init__(coin_id, coin_symbol, config)
        self.model = LinearRegression(
            fit_intercept=self.config.get("fit_intercept", True),
            positive=self.config.get("positive", False),
        )

    def model_name(self) -> str:
        return "LinearRegression"

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        if X_train.size == 0 or y_train.size == 0:
            raise ValueError("Cannot train on empty data")

        logger.info(f"Training LinearRegression on {len(X_train)} samples...")
        self.model.fit(X_train, y_train)
        logger.info("LinearRegression training complete")

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        if X_test.size == 0:
            raise ValueError("Cannot predict on empty data")

        predictions = self.model.predict(X_test)
        logger.info(f"Made {len(predictions)} LinearRegression predictions")
        return predictions.astype(np.float32)
