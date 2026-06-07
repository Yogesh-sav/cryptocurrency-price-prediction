"""
Evaluation metrics for ML model predictions.
Computes MAE, RMSE, MAPE, R2, and directional accuracy.
"""

import numpy as np
import logging
from typing import Dict

logger = logging.getLogger(__name__)

def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error: average of absolute differences.

    MAE = mean(|y_true - y_pred|)
    """
    return np.mean(np.abs(y_true - y_pred))

def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error: penalizes large errors more.

    RMSE = sqrt(mean((y_true - y_pred)^2))
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Percentage Error: error as % of actual value.

    MAPE = mean(|y_true - y_pred| / |y_true|) * 100

    Returns:
        MAPE as percentage (0-100)
    """
    # Avoid division by zero
    mask = y_true != 0
    if not np.any(mask):
        return 0.0

    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return mape

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    R-squared score: variance explained by the model.

    Returns:
        R2 score. 1.0 is perfect; values below 0 mean worse than predicting the mean.
    """
    if len(y_true) == 0:
        return 0.0

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return 1 - (ss_res / ss_tot)

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Directional Accuracy: % of time predicted direction matches actual.

    For trading: does model correctly predict price up/down/stable?

    Returns:
        Directional accuracy as percentage (0-100)
    """
    if len(y_true) < 2:
        return 0.0

    # Get day-to-day directions
    true_direction = np.diff(y_true)  # Positive = price increase
    pred_direction = np.diff(y_pred)

    # Count correct directions
    correct = np.sum((true_direction * pred_direction) > 0)
    total = len(true_direction)

    accuracy = (correct / total) * 100 if total > 0 else 0.0
    return accuracy

def generate_report(
    coin_symbol: str,
    model_name: str,
    metrics: Dict[str, float]
) -> str:
    """
    Generate formatted metrics report.

    Args:
        coin_symbol: Cryptocurrency ticker (e.g., 'BTC')
        model_name: Model type (e.g., 'RandomForest')
        metrics: Dict with MAE, RMSE, MAPE, directional_accuracy

    Returns:
        Formatted report string
    """
    report = f"\n{'='*60}\n"
    report += f"{coin_symbol} - {model_name}\n"
    report += f"{'='*60}\n"
    report += f"MAE (Mean Absolute Error):     ${metrics.get('mae', 0):.4f}\n"
    report += f"RMSE (Root Mean Squared):      ${metrics.get('rmse', 0):.4f}\n"
    report += f"MAPE (Mean Absolute %):        {metrics.get('mape', 0):.2f}%\n"
    report += f"R2 Score:                      {metrics.get('r2_score', 0):.4f}\n"
    report += f"Directional Accuracy:          {metrics.get('directional_accuracy', 0):.2f}%\n"
    report += f"{'='*60}\n"

    return report

def compare_metrics(
    metrics1: Dict[str, float],
    metrics2: Dict[str, float],
    model1_name: str,
    model2_name: str
) -> str:
    """
    Compare two sets of metrics.

    Args:
        metrics1: First model's metrics
        metrics2: Second model's metrics
        model1_name: Name of first model
        model2_name: Name of second model

    Returns:
        Comparison report string
    """
    mae1 = metrics1.get("mae", 0)
    mae2 = metrics2.get("mae", 0)
    mae_diff = mae2 - mae1
    mae_pct = (mae_diff / mae1 * 100) if mae1 != 0 else 0

    report = f"\n{'='*60}\n"
    report += f"Comparison: {model1_name} vs {model2_name}\n"
    report += f"{'='*60}\n"
    report += f"MAE:   {mae1:.4f} vs {mae2:.4f} "
    report += f"(diff: {mae_diff:+.4f}, {mae_pct:+.1f}%)\n"
    report += f"RMSE:  {metrics1.get('rmse', 0):.4f} vs {metrics2.get('rmse', 0):.4f}\n"
    report += f"MAPE:  {metrics1.get('mape', 0):.2f}% vs {metrics2.get('mape', 0):.2f}%\n"
    report += f"R2:    {metrics1.get('r2_score', 0):.4f} vs {metrics2.get('r2_score', 0):.4f}\n"
    report += f"Winner: {'Model 1' if mae1 < mae2 else 'Model 2'} (lower MAE)\n"
    report += f"{'='*60}\n"

    return report
