"""
LSTM model trainer for cryptocurrency price prediction.
Deep learning sequential model using Keras/TensorFlow.
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from src.training.base_trainer import BaseTrainer

logger = logging.getLogger(__name__)

class LSTMTrainer(BaseTrainer):
    """LSTM model trainer (deep learning)."""

    def __init__(self, coin_id: int, coin_symbol: str, config: dict = None):
        """
        Initialize LSTM trainer.

        Args:
            coin_id: Database coin ID
            coin_symbol: Coin ticker (BTC, ETH, etc)
            config: Hyperparameter dict with keys:
                - lookback: Sequence length (default 30)
                - lstm_units: LSTM units (default 64)
                - dropout: Dropout rate (default 0.2)
                - epochs: Training epochs (default 50)
                - batch_size: Batch size (default 16)
                - validation_split: Validation split ratio (default 0.1)
                - random_seed: Random seed (default 42)
        """
        super().__init__(coin_id, coin_symbol, config)

        # Load config or use defaults
        self.lookback = self.config.get("lookback", 30)
        self.lstm_units = self.config.get("lstm_units", 64)
        self.dropout = self.config.get("dropout", 0.2)
        self.epochs = self.config.get("epochs", 50)
        self.batch_size = self.config.get("batch_size", 16)
        self.validation_split = self.config.get("validation_split", 0.1)
        self.random_seed = self.config.get("random_seed", 42)

        # Set TensorFlow random seed for reproducibility
        tf.random.set_seed(self.random_seed)
        np.random.seed(self.random_seed)

        self.model = None
        self.scaler = None  # Will store normalization stats

        logger.info(
            f"LSTMTrainer initialized for {coin_symbol}: "
            f"lookback={self.lookback}, lstm_units={self.lstm_units}, dropout={self.dropout}"
        )

    def model_name(self) -> str:
        """Return model type name."""
        return "LSTM"

    def _create_sequences(self, X: np.ndarray, y: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.

        Uses sliding window of size `lookback` to create sequences.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target vector (n_samples,)
            lookback: Sequence length

        Returns:
            (X_seq, y_seq) for training
        """
        X_seq = []
        y_seq = []

        for i in range(len(X) - lookback):
            X_seq.append(X[i:i + lookback])
            y_seq.append(y[i + lookback])

        return np.array(X_seq), np.array(y_seq)

    def _build_model(self, input_shape: Tuple) -> Sequential:
        """
        Build LSTM neural network model.

        Args:
            input_shape: (sequence_length, n_features)

        Returns:
            Compiled Keras model
        """
        model = Sequential([
            LSTM(self.lstm_units, activation="relu", input_shape=input_shape),
            Dropout(self.dropout),
            Dense(32, activation="relu"),
            Dropout(self.dropout),
            Dense(1)  # Output layer for price prediction
        ])

        optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])

        logger.info(f"LSTM model architecture:\n{model.summary()}")

        return model

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train LSTM model.

        Args:
            X_train: Feature matrix (n_samples, n_features)
            y_train: Target vector (n_samples,)
        """
        if X_train.size == 0 or y_train.size == 0:
            raise ValueError("Cannot train on empty data")

        logger.info(f"Preparing LSTM sequences (lookback={self.lookback})...")

        # Create sequences
        X_seq, y_seq = self._create_sequences(X_train, y_train, self.lookback)

        if len(X_seq) == 0:
            raise ValueError("Not enough data to create sequences")

        logger.info(f"Created {len(X_seq)} sequences of length {self.lookback}")
        logger.info(f"Training LSTM on {len(X_seq)} samples...")

        # Normalize data
        X_mean = X_seq.mean()
        X_std = X_seq.std() + 1e-8
        X_seq_norm = (X_seq - X_mean) / X_std

        self.scaler = {"mean": X_mean, "std": X_std}

        # Build and train model
        input_shape = (X_seq_norm.shape[1], X_seq_norm.shape[2])
        self.model = self._build_model(input_shape)

        # Early stopping to prevent overfitting
        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )

        history = self.model.fit(
            X_seq_norm, y_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            callbacks=[early_stop],
            verbose=0
        )

        logger.info(f"LSTM training complete (final loss: {history.history['loss'][-1]:.6f})")

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Make predictions using LSTM.

        Args:
            X_test: Test feature matrix (n_samples, n_features)

        Returns:
            Predicted prices (n_samples,)
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        if X_test.size == 0:
            raise ValueError("Cannot predict on empty data")

        # Create sequences for test set
        X_seq, _ = self._create_sequences(X_test, np.zeros(len(X_test)), self.lookback)

        if len(X_seq) == 0:
            raise ValueError("Not enough test data to create sequences")

        # Normalize test data using training stats
        if self.scaler:
            X_seq_norm = (X_seq - self.scaler["mean"]) / (self.scaler["std"] + 1e-8)
        else:
            X_seq_norm = X_seq

        # Make predictions
        predictions = self.model.predict(X_seq_norm, verbose=0)
        predictions = predictions.flatten()

        logger.info(f"Made {len(predictions)} LSTM predictions")

        return np.array(predictions, dtype=np.float32)

    def prepare_features(self, df: pd.DataFrame, feature_cols: list = None, target_col: str = "target_next_close") -> Tuple[np.ndarray, np.ndarray]:
        """
        Override prepare_features for LSTM.

        Uses normalized features for better neural network training.

        Args:
            df: Input dataframe
            feature_cols: List of feature columns
            target_col: Target column name

        Returns:
            (X, y) with normalized features
        """
        if df.empty:
            logger.error("Cannot prepare features from empty dataframe")
            return np.array([]), np.array([])

        if feature_cols is None:
            feature_cols = [
                "open", "high", "low", "volume",
                "daily_return", "ma_7", "ma_30", "volatility_30", "high_low_ratio"
            ]

        df_filled = df[feature_cols + [target_col]].copy()
        df_filled[feature_cols] = df_filled[feature_cols].ffill().bfill()
        df_filled = df_filled.dropna(subset=feature_cols + [target_col])

        X = df_filled[feature_cols].values.astype(np.float32)
        y = df_filled[target_col].values.astype(np.float32)

        # Normalize features (important for neural networks)
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0) + 1e-8
        X_norm = (X - X_mean) / X_std

        logger.info(f"Prepared LSTM features: X shape={X_norm.shape}, y shape={y.shape}")

        return X_norm, y
