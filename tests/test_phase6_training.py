#!/usr/bin/env python3
"""
Integration tests for Phase 6 ML Pipeline.
Tests all model trainers without requiring database connection.
"""

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.train_random_forest import RandomForestTrainer
from src.training.train_arima import ARIMATrainer
from src.training.train_lstm import LSTMTrainer
from src.evaluation.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
    directional_accuracy,
)
from src.evaluation.model_comparison import ModelComparison

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Generate synthetic data for testing
def generate_test_data(n_samples: int = 200) -> tuple:
    """Generate synthetic cryptocurrency price data."""
    np.random.seed(42)

    # Create synthetic features
    X = np.random.randn(n_samples, 9).astype(np.float32)  # 9 features
    X = np.clip(X, -3, 3) * 100 + 1000  # Scale to realistic range

    # Create target (prices with some correlation to features)
    y = (X[:, 0] * 0.3 + X[:, 1] * 0.2 + np.random.randn(n_samples) * 50 + 1000).astype(np.float32)

    # Split temporally (80/20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    return X_train, y_train, X_test, y_test

def test_evaluation_metrics():
    """Test evaluation metric calculations."""
    logger.info("="*60)
    logger.info("TEST 1: Evaluation Metrics")
    logger.info("="*60)

    y_true = np.array([100, 110, 105, 115, 120], dtype=np.float32)
    y_pred = np.array([102, 108, 107, 113, 118], dtype=np.float32)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    da = directional_accuracy(y_true, y_pred)

    logger.info(f"✓ MAE: {mae:.4f}")
    logger.info(f"✓ RMSE: {rmse:.4f}")
    logger.info(f"✓ MAPE: {mape:.2f}%")
    logger.info(f"✓ Directional Accuracy: {da:.2f}%")

    assert mae > 0, "MAE should be positive"
    assert rmse >= mae, "RMSE should be >= MAE"
    assert 0 <= mape <= 100, "MAPE should be 0-100%"
    assert 0 <= da <= 100, "DA should be 0-100%"

    logger.info("✓ All metrics valid\n")

def test_random_forest_trainer():
    """Test Random Forest trainer."""
    logger.info("="*60)
    logger.info("TEST 2: Random Forest Trainer")
    logger.info("="*60)

    X_train, y_train, X_test, y_test = generate_test_data()

    config = {
        "n_estimators": 10,  # Small for fast test
        "max_depth": 5,
        "random_state": 42,
    }

    trainer = RandomForestTrainer(1, "TEST", config)

    # Train
    logger.info("Training RandomForest...")
    trainer.train(X_train, y_train)

    # Predict
    y_pred = trainer.predict(X_test)

    assert len(y_pred) == len(y_test), "Prediction length mismatch"
    assert not np.isnan(y_pred).any(), "Predictions contain NaN"

    # Evaluate
    metrics = trainer.evaluate(y_test, y_pred)

    logger.info(f"✓ Predictions: {len(y_pred)} samples")
    logger.info(f"✓ MAE: {metrics['mae']:.4f}")
    logger.info(f"✓ RMSE: {metrics['rmse']:.4f}")
    logger.info(f"✓ MAPE: {metrics['mape']:.2f}%")

    # Get feature importance
    importance = trainer.get_feature_importance()
    logger.info(f"✓ Feature importance dict: {len(importance)} features\n")

def test_arima_trainer():
    """Test ARIMA trainer."""
    logger.info("="*60)
    logger.info("TEST 3: ARIMA Trainer")
    logger.info("="*60)

    _, y_train, _, y_test = generate_test_data()

    config = {
        "order": [2, 1, 2],  # Smaller order for test stability
        "seasonal": False,
    }

    trainer = ARIMATrainer(1, "TEST", config)

    # Train
    logger.info("Training ARIMA...")
    trainer.train(None, y_train)

    # Predict
    y_pred = trainer.predict(y_test)

    assert len(y_pred) == len(y_test), "Prediction length mismatch"
    assert not np.isnan(y_pred).any(), "Predictions contain NaN"

    logger.info(f"✓ Predictions: {len(y_pred)} samples")
    logger.info(f"✓ ARIMA forecast complete\n")

def test_lstm_trainer():
    """Test LSTM trainer."""
    logger.info("="*60)
    logger.info("TEST 4: LSTM Trainer")
    logger.info("="*60)

    X_train, y_train, X_test, y_test = generate_test_data(n_samples=500)

    config = {
        "lookback": 10,
        "lstm_units": 32,
        "dropout": 0.2,
        "epochs": 5,  # Few epochs for test speed
        "batch_size": 16,
        "validation_split": 0.1,
        "random_seed": 42,
    }

    trainer = LSTMTrainer(1, "TEST", config)

    # Train
    logger.info("Training LSTM...")
    trainer.train(X_train, y_train)

    # Predict
    y_pred = trainer.predict(X_test)

    assert len(y_pred) > 0, "No predictions generated"
    assert not np.isnan(y_pred).any(), "Predictions contain NaN"

    logger.info(f"✓ Predictions: {len(y_pred)} samples")
    logger.info(f"✓ LSTM training complete\n")

def test_model_comparison():
    """Test model comparison functionality."""
    logger.info("="*60)
    logger.info("TEST 5: Model Comparison")
    logger.info("="*60)

    comparison = ModelComparison()

    # Add sample results
    metrics1 = {"mae": 5.2, "rmse": 6.1, "mape": 2.5, "directional_accuracy": 65.0}
    metrics2 = {"mae": 4.8, "rmse": 5.9, "mape": 2.3, "directional_accuracy": 68.0}
    metrics3 = {"mae": 6.1, "rmse": 7.2, "mape": 3.1, "directional_accuracy": 62.0}

    comparison.add_result("BTC", "RandomForest", metrics1, 100, 25)
    comparison.add_result("BTC", "ARIMA", metrics2, 100, 25)
    comparison.add_result("BTC", "LSTM", metrics3, 100, 25)

    # Get comparison table
    df = comparison.comparison_table()
    assert len(df) == 3, "Should have 3 results"
    logger.info(f"✓ Comparison table: {len(df)} rows")

    # Get best model
    best = comparison.best_model_per_coin()
    assert "BTC" in best, "BTC should be in best models"
    assert best["BTC"][0] == "ARIMA", "ARIMA should be best (lowest MAE)"
    logger.info(f"✓ Best model for BTC: {best['BTC'][0]}")

    # Get distribution
    dist = comparison.model_distribution()
    assert dist["ARIMA"] == 1, "ARIMA should be best for 1 coin"
    logger.info(f"✓ Model distribution: {dist}\n")

def main():
    """Run all tests."""
    try:
        logger.info("\n")
        logger.info("╔" + "="*58 + "╗")
        logger.info("║       PHASE 6: ML PIPELINE - INTEGRATION TESTS     ║")
        logger.info("╚" + "="*58 + "╝")

        test_evaluation_metrics()
        test_random_forest_trainer()
        test_arima_trainer()
        test_lstm_trainer()
        test_model_comparison()

        logger.info("="*60)
        logger.info("ALL TESTS PASSED ✓")
        logger.info("="*60)
        logger.info("\nPhase 6 Ready for Production:")
        logger.info("  ✓ Random Forest baseline model")
        logger.info("  ✓ ARIMA statistical model")
        logger.info("  ✓ LSTM deep learning model")
        logger.info("  ✓ Evaluation metrics (MAE, RMSE, MAPE)")
        logger.info("  ✓ Model comparison & selection")
        logger.info("\nNext Steps:")
        logger.info("  1. Start MariaDB container: docker compose up -d")
        logger.info("  2. Run full training: python src/training/train_all_models.py")
        logger.info("  3. Proceed to Phase 7: MLflow integration")

        return True

    except Exception as e:
        logger.error(f"\n✗ TEST FAILED: {e}", exc_info=True)
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
