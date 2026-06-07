"""
Random Forest model trainer for cryptocurrency price prediction.
"""

import logging
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from src.training.base_trainer import BaseTrainer

logger = logging.getLogger(__name__)

class RandomForestTrainer(BaseTrainer):
    """Random Forest model trainer."""

    def __init__(self, coin_id: int, coin_symbol: str, config: dict = None):
        """
        Initialize Random Forest trainer.

        Args:
            coin_id: Database coin ID
            coin_symbol: Coin ticker (BTC, ETH, etc)
            config: Hyperparameter dict with keys:
                - n_estimators: Number of trees (default 100)
                - max_depth: Max tree depth (default 15)
                - min_samples_split: Min samples to split (default 10)
                - random_state: Random seed (default 42)
        """
        super().__init__(coin_id, coin_symbol, config)

        # Load config or use defaults
        self.n_estimators = self.config.get("n_estimators", 100)
        self.max_depth = self.config.get("max_depth", 15)
        self.min_samples_split = self.config.get("min_samples_split", 10)
        self.random_state = self.config.get("random_state", 42)

        # Initialize model
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
            n_jobs=-1,  # Use all CPU cores
            verbose=0,
        )

        logger.info(
            f"RandomForestTrainer initialized for {coin_symbol}: "
            f"n_estimators={self.n_estimators}, max_depth={self.max_depth}"
        )

    def model_name(self) -> str:
        """Return model type name."""
        return "RandomForest"

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train Random Forest model.

        Args:
            X_train: Feature matrix (n_samples, n_features)
            y_train: Target vector (n_samples,)
        """
        if X_train.size == 0 or y_train.size == 0:
            raise ValueError("Cannot train on empty data")

        logger.info(f"Training RandomForest on {len(X_train)} samples...")

        self.model.fit(X_train, y_train)

        logger.info(f"RandomForest training complete")

        # Log feature importance
        feature_importance = self.model.feature_importances_
        top_features_idx = np.argsort(feature_importance)[-5:][::-1]

        logger.info("Top 5 important features:")
        for i, idx in enumerate(top_features_idx, 1):
            logger.info(f"  {i}. Feature {idx}: {feature_importance[idx]:.4f}")

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Make predictions on test data.

        Args:
            X_test: Test feature matrix (n_samples, n_features)

        Returns:
            Predicted prices (n_samples,)
        """
        if X_test.size == 0:
            raise ValueError("Cannot predict on empty data")

        predictions = self.model.predict(X_test)

        logger.info(f"Made {len(predictions)} predictions")

        return predictions

    def get_feature_importance(self) -> dict:
        """
        Get feature importance from trained model.

        Returns:
            Dict mapping feature_idx → importance_score
        """
        if self.model is None:
            logger.warning("Model not trained yet")
            return {}

        importance = self.model.feature_importances_
        feature_names = [
            "open", "high", "low", "volume",
            "daily_return", "ma_7", "ma_30", "volatility_30", "high_low_ratio"
        ]

        importance_dict = {
            name: float(imp) for name, imp in zip(feature_names, importance)
        }

        return importance_dict
