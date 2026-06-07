"""
Model drift detection engine.
Monitors model performance degradation and triggers alerts/retraining.
"""

import logging
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

DRIFT_THRESHOLD = 0.05  # 5% allowed degradation
CRITICAL_THRESHOLD = 0.10  # 10% critical degradation


class DriftDetector:
    """Detects model performance drift from baseline metrics."""

    def __init__(self, drift_threshold: float = DRIFT_THRESHOLD):
        """
        Initialize drift detector.

        Args:
            drift_threshold: Fraction (e.g., 0.05 = 5%) to flag as drift
        """
        self.drift_threshold = drift_threshold
        self.baseline_metrics = {}

    def set_baseline(self, coin_symbol: str, model_name: str, metrics: Dict[str, float]):
        """
        Set baseline metrics for a model and coin combination.

        Args:
            coin_symbol: Cryptocurrency ticker (e.g., 'BTC')
            model_name: Model type (e.g., 'RandomForest')
            metrics: Dict with 'mae', 'rmse', 'mape', 'directional_accuracy'
        """
        key = f"{coin_symbol}-{model_name}"
        self.baseline_metrics[key] = metrics.copy()

        logger.info(
            f"Baseline set for {key}: "
            f"MAE={metrics.get('mae', 'N/A'):.4f}, "
            f"RMSE={metrics.get('rmse', 'N/A'):.4f}"
        )

    def detect_drift(
        self,
        coin_symbol: str,
        model_name: str,
        current_metrics: Dict[str, float],
    ) -> Tuple[bool, str, float]:
        """
        Detect if current metrics show drift from baseline.

        Args:
            coin_symbol: Cryptocurrency ticker
            model_name: Model type
            current_metrics: Dict with current 'mae', 'rmse', 'mape', 'directional_accuracy'

        Returns:
            Tuple of (is_drift, severity, degradation_percent)
            - is_drift: True if drift detected
            - severity: 'info', 'warning', or 'critical'
            - degradation_percent: Percentage increase in MAE
        """
        key = f"{coin_symbol}-{model_name}"

        if key not in self.baseline_metrics:
            logger.warning(f"No baseline found for {key}")
            return False, "info", 0.0

        baseline = self.baseline_metrics[key]
        baseline_mae = baseline.get("mae", float("inf"))
        current_mae = current_metrics.get("mae", 0)

        if baseline_mae == 0:
            return False, "info", 0.0

        # Calculate degradation percentage
        degradation = (current_mae - baseline_mae) / baseline_mae

        if degradation > CRITICAL_THRESHOLD:
            logger.error(
                f"CRITICAL DRIFT for {key}: "
                f"MAE degraded {degradation*100:.1f}% "
                f"(baseline: {baseline_mae:.4f}, current: {current_mae:.4f})"
            )
            return True, "critical", degradation * 100

        elif degradation > self.drift_threshold:
            logger.warning(
                f"DRIFT DETECTED for {key}: "
                f"MAE increased {degradation*100:.1f}% "
                f"(baseline: {baseline_mae:.4f}, current: {current_mae:.4f})"
            )
            return True, "warning", degradation * 100

        else:
            logger.info(
                f"No drift for {key}: "
                f"MAE change {degradation*100:+.1f}% (within threshold)"
            )
            return False, "info", degradation * 100

    def get_baseline(self, coin_symbol: str, model_name: str) -> Optional[Dict]:
        """Get baseline metrics for a model."""
        key = f"{coin_symbol}-{model_name}"
        return self.baseline_metrics.get(key)

    def compare_models(
        self,
        coin_symbol: str,
        model_a: str,
        metrics_a: Dict[str, float],
        model_b: str,
        metrics_b: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Compare performance of two models.

        Returns:
            Dict with performance comparison metrics
        """
        mae_improvement = (
            (metrics_a.get("mae", 0) - metrics_b.get("mae", 0))
            / metrics_a.get("mae", 1)
            * 100
        )

        return {
            "coin_symbol": coin_symbol,
            "model_a": model_a,
            "model_b": model_b,
            "model_a_mae": metrics_a.get("mae", 0),
            "model_b_mae": metrics_b.get("mae", 0),
            "mae_improvement_percent": mae_improvement,
            "winner": model_b if mae_improvement > 0 else model_a,
        }
