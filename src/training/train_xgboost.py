"""XGBoost trainer for cryptocurrency price prediction."""

import logging

import numpy as np
from xgboost import XGBRegressor

from src.training.base_trainer import BaseTrainer

logger = logging.getLogger(__name__)


class XGBoostTrainer(BaseTrainer):
    """Gradient boosted tree trainer using XGBoost."""

    def __init__(self, coin_id: int, coin_symbol: str, config: dict = None):
        super().__init__(coin_id, coin_symbol, config)
        self.model = XGBRegressor(
            n_estimators=self.config.get("n_estimators", 200),
            max_depth=self.config.get("max_depth", 4),
            learning_rate=self.config.get("learning_rate", 0.05),
            subsample=self.config.get("subsample", 0.9),
            colsample_bytree=self.config.get("colsample_bytree", 0.9),
            objective="reg:squarederror",
            random_state=self.config.get("random_state", 42),
            n_jobs=self.config.get("n_jobs", -1),
        )

    def model_name(self) -> str:
        return "XGBoost"

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        if X_train.size == 0 or y_train.size == 0:
            raise ValueError("Cannot train on empty data")

        logger.info(f"Training XGBoost on {len(X_train)} samples...")
        self.model.fit(X_train, y_train)
        logger.info("XGBoost training complete")

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        if X_test.size == 0:
            raise ValueError("Cannot predict on empty data")

        predictions = self.model.predict(X_test)
        logger.info(f"Made {len(predictions)} XGBoost predictions")
        return predictions.astype(np.float32)
