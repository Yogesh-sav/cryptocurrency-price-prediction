"""
Base trainer class with shared logic for all ML models.
Handles data loading, temporal splitting, feature prep, evaluation, and model saving.
"""

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
import pandas as pd
from sqlalchemy import text
import joblib
import mlflow

from src.database.connection import get_db_context
from src.training.mlflow_utils import (
    log_training_params,
    log_metrics,
    log_model_artifact,
    log_training_summary,
)

logger = logging.getLogger(__name__)

class BaseTrainer(ABC):
    """Abstract base class for all model trainers."""

    def __init__(self, coin_id: int, coin_symbol: str, config: Dict = None):
        """
        Initialize trainer for a specific cryptocurrency.

        Args:
            coin_id: Database coin_id
            coin_symbol: Coin ticker (BTC, ETH, etc)
            config: Hyperparameter configuration dict
        """
        self.coin_id = coin_id
        self.coin_symbol = coin_symbol
        self.config = config or {}
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)

    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the model. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def model_name(self) -> str:
        """Return model type name (e.g., 'RandomForest')."""
        pass

    def get_coin_data(self) -> pd.DataFrame:
        """
        Load cryptocurrency data from database.

        Returns:
            DataFrame with columns: date, open, high, low, close, volume,
                                   daily_return, ma_7, ma_30, volatility_30, high_low_ratio
        """
        try:
            with get_db_context() as session:
                result = session.execute(
                    text("""
                        SELECT
                            t.full_date as date,
                            f.open_price as open,
                            f.high_price as high,
                            f.low_price as low,
                            f.close_price as close,
                            f.volume,
                            f.daily_return,
                            f.ma_7,
                            f.ma_30,
                            f.volatility_30,
                            f.high_low_ratio,
                            f.target_next_close
                        FROM crypto_mlops.fact_crypto_prices f
                        JOIN crypto_mlops.dim_time t ON f.time_id = t.time_id
                        WHERE f.coin_id = :coin_id
                        ORDER BY t.full_date
                    """),
                    {"coin_id": self.coin_id}
                ).fetchall()

                columns = [
                    "date", "open", "high", "low", "close", "volume",
                    "daily_return", "ma_7", "ma_30", "volatility_30",
                    "high_low_ratio", "target_next_close"
                ]
                df = pd.DataFrame(result, columns=columns)

                if df.empty:
                    logger.error(f"No data found for coin_id={self.coin_id}")
                    return df

                df["date"] = pd.to_datetime(df["date"])
                logger.info(f"Loaded {len(df)} rows for {self.coin_symbol}")

                return df

        except Exception as e:
            logger.error(f"Error loading coin data: {e}")
            return pd.DataFrame()

    def temporal_split(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.8
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data temporally (chronological order).
        Preserves time-series patterns by not randomizing.

        Args:
            df: DataFrame with date column
            train_ratio: Fraction for training (default 80/20)

        Returns:
            (train_df, test_df)
        """
        if df.empty:
            logger.error("Cannot split empty dataframe")
            return pd.DataFrame(), pd.DataFrame()

        split_idx = int(len(df) * train_ratio)

        train_df = df.iloc[:split_idx].reset_index(drop=True)
        test_df = df.iloc[split_idx:].reset_index(drop=True)

        logger.info(
            f"Temporal split: {len(train_df)} train "
            f"({train_df['date'].min().date()}-{train_df['date'].max().date()}), "
            f"{len(test_df)} test "
            f"({test_df['date'].min().date()}-{test_df['date'].max().date()})"
        )

        return train_df, test_df

    def prepare_features(
        self,
        df: pd.DataFrame,
        feature_cols: list = None,
        target_col: str = "target_next_close"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare feature matrix and target vector.

        Args:
            df: Input dataframe
            feature_cols: List of feature columns. If None, uses default engineered features
            target_col: Name of target column

        Returns:
            (X, y) where X is features matrix, y is target vector
        """
        if df.empty:
            logger.error("Cannot prepare features from empty dataframe")
            return np.array([]), np.array([])

        if feature_cols is None:
            # Default engineered features
            feature_cols = [
                "open", "high", "low", "volume",
                "daily_return", "ma_7", "ma_30", "volatility_30", "high_low_ratio"
            ]

        df_filled = df[feature_cols + [target_col]].copy()
        df_filled[feature_cols] = df_filled[feature_cols].ffill().bfill()

        # Remove rows without a real supervised target.
        df_filled = df_filled.dropna(subset=feature_cols + [target_col])

        X = df_filled[feature_cols].values.astype(np.float32)
        y = df_filled[target_col].values.astype(np.float32)

        logger.info(f"Prepared features: X shape={X.shape}, y shape={y.shape}")

        return X, y

    def save_model(self, model, suffix: str = "") -> str:
        """
        Save trained model using joblib.

        Args:
            model: Trained model object
            suffix: Optional suffix (e.g., model type name)

        Returns:
            Path to saved model file
        """
        if suffix:
            filename = f"{self.coin_symbol}_{suffix}_model.joblib"
        else:
            filename = f"{self.coin_symbol}_model.joblib"

        filepath = self.models_dir / filename
        joblib.dump(model, filepath)

        logger.info(f"Model saved: {filepath}")
        return str(filepath)

    def load_model(self, suffix: str = "") -> Optional[object]:
        """
        Load previously saved model.

        Args:
            suffix: Optional suffix used when saving

        Returns:
            Loaded model object or None if not found
        """
        if suffix:
            filename = f"{self.coin_symbol}_{suffix}_model.joblib"
        else:
            filename = f"{self.coin_symbol}_model.joblib"

        filepath = self.models_dir / filename

        if not filepath.exists():
            logger.warning(f"Model file not found: {filepath}")
            return None

        model = joblib.load(filepath)
        logger.info(f"Model loaded: {filepath}")
        return model

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate predictions using standard metrics.

        Args:
            y_true: Actual values
            y_pred: Predicted values

        Returns:
            Dict with MAE, RMSE, MAPE, directional_accuracy
        """
        from src.evaluation.metrics import (
            mean_absolute_error,
            root_mean_squared_error,
            mean_absolute_percentage_error,
            directional_accuracy,
            r2_score,
        )

        mae = mean_absolute_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        da = directional_accuracy(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        metrics = {
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "directional_accuracy": da,
            "r2_score": r2,
        }

        logger.info(
            f"{self.coin_symbol} - {self.model_name()} Metrics: "
            f"MAE={mae:.4f}, RMSE={rmse:.4f}, MAPE={mape:.4f}%, "
            f"R2={r2:.4f}, DA={da:.2f}%"
        )

        return metrics

    def train_and_evaluate(self) -> Tuple[bool, Dict]:
        """
        Full training pipeline: load, split, train, evaluate, save, log to MLflow.

        Returns:
            (success, results_dict)
        """
        results = {
            "coin_symbol": self.coin_symbol,
            "model_name": self.model_name(),
            "train_rows": 0,
            "test_rows": 0,
            "metrics": {},
            "model_path": None,
            "run_id": None,
        }

        # Wrap entire training in MLflow run
        try:
            with mlflow.start_run(run_name=f"{self.coin_symbol}-{self.model_name()}") as run:
                results["run_id"] = run.info.run_id  # Capture run_id for retraining
                start_time = time.time()

                # Log hyperparameters
                log_training_params(self.model_name(), self.config)

                # Load data
                df = self.get_coin_data()
                if df.empty:
                    logger.error("Failed to load data")
                    mlflow.end_run(status="FAILED")
                    return False, results

                # Split
                train_df, test_df = self.temporal_split(df)
                results["train_rows"] = len(train_df)
                results["test_rows"] = len(test_df)

                # Prepare features
                X_train, y_train = self.prepare_features(train_df)
                X_test, y_test = self.prepare_features(test_df)

                if len(X_train) == 0 or len(X_test) == 0:
                    logger.error("Failed to prepare features")
                    mlflow.end_run(status="FAILED")
                    return False, results

                # Train
                logger.info(f"Training {self.model_name()} for {self.coin_symbol}...")
                self.train(X_train, y_train)

                # Predict
                y_pred = self.predict(X_test)
                if len(y_pred) != len(y_test):
                    min_len = min(len(y_pred), len(y_test))
                    logger.warning(
                        "%s returned %s predictions for %s targets; evaluating aligned tail of %s rows",
                        self.model_name(),
                        len(y_pred),
                        len(y_test),
                        min_len,
                    )
                    y_pred = y_pred[-min_len:]
                    y_test = y_test[-min_len:]

                # Evaluate
                metrics = self.evaluate(y_test, y_pred)
                results["metrics"] = metrics

                # Log metrics to MLflow
                log_metrics(metrics)

                # Save model
                model_path = self.save_model(self.model, suffix=self.model_name().lower())
                results["model_path"] = model_path

                # Log model artifact
                if model_path and Path(model_path).exists():
                    log_model_artifact(model_path)

                # Log training duration
                duration = time.time() - start_time
                log_training_summary(self.coin_symbol, results, duration)

                logger.info(f"Training complete for {self.coin_symbol}")
                mlflow.end_run(status="FINISHED")

                return True, results

        except Exception as e:
            logger.error(f"Error in training pipeline: {e}", exc_info=True)
            mlflow.end_run(status="FAILED")
            return False, results
