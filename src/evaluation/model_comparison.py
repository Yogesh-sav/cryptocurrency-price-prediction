"""
Model comparison utilities for evaluating best model per coin.
"""

import logging
from typing import Dict, List, Tuple
import pandas as pd

logger = logging.getLogger(__name__)

class ModelComparison:
    """Compare model performance across coins and select best model."""

    def __init__(self):
        self.results = []

    def add_result(
        self,
        coin_symbol: str,
        model_name: str,
        metrics: Dict[str, float],
        train_rows: int,
        test_rows: int
    ) -> None:
        """
        Add training result to comparison.

        Args:
            coin_symbol: Cryptocurrency ticker
            model_name: Model type name
            metrics: Dict with MAE, RMSE, MAPE, directional_accuracy
            train_rows: Number of training samples
            test_rows: Number of test samples
        """
        result = {
            "coin": coin_symbol,
            "model": model_name,
            "mae": metrics.get("mae", 0),
            "rmse": metrics.get("rmse", 0),
            "mape": metrics.get("mape", 0),
            "r2_score": metrics.get("r2_score", 0),
            "directional_accuracy": metrics.get("directional_accuracy", 0),
            "train_rows": train_rows,
            "test_rows": test_rows,
        }
        self.results.append(result)

    def best_model_per_coin(self) -> Dict[str, Tuple[str, Dict]]:
        """
        Find best model for each coin (by lowest MAE).

        Returns:
            Dict mapping coin → (model_name, metrics_dict)
        """
        if not self.results:
            logger.warning("No results to compare")
            return {}

        df = pd.DataFrame(self.results)
        best_models = {}

        for coin in df["coin"].unique():
            coin_df = df[df["coin"] == coin]
            best_idx = coin_df["mae"].idxmin()
            best_row = coin_df.loc[best_idx]

            best_models[coin] = (
                best_row["model"],
                {
                    "mae": best_row["mae"],
                    "rmse": best_row["rmse"],
                    "mape": best_row["mape"],
                    "r2_score": best_row["r2_score"],
                    "directional_accuracy": best_row["directional_accuracy"],
                }
            )

        return best_models

    def comparison_table(self) -> pd.DataFrame:
        """
        Get comparison results as table.

        Returns:
            DataFrame with all results
        """
        if not self.results:
            return pd.DataFrame()

        df = pd.DataFrame(self.results)
        # Sort by coin and MAE
        df = df.sort_values(["coin", "mae"]).reset_index(drop=True)

        return df

    def summary_report(self) -> str:
        """
        Generate summary report of all results.

        Returns:
            Formatted report string
        """
        if not self.results:
            return "No results to report"

        report = "\n" + "="*100 + "\n"
        report += "MODEL COMPARISON SUMMARY\n"
        report += "="*100 + "\n"

        df = self.comparison_table()

        # Group by coin
        for coin in sorted(df["coin"].unique()):
            coin_df = df[df["coin"] == coin]

            report += f"\n{coin}:\n"
            report += "-" * 100 + "\n"

            for _, row in coin_df.iterrows():
                report += (
                    f"  {row['model']:15} | "
                    f"MAE: ${row['mae']:8.4f} | "
                    f"RMSE: ${row['rmse']:8.4f} | "
                    f"MAPE: {row['mape']:6.2f}% | "
                    f"R2: {row['r2_score']:7.4f} | "
                    f"Dir.Acc: {row['directional_accuracy']:6.2f}%\n"
                )

            # Highlight best
            best_row = coin_df.loc[coin_df["mae"].idxmin()]
            report += f"  ✓ BEST: {best_row['model']} (MAE: ${best_row['mae']:.4f})\n"

        report += "\n" + "="*100 + "\n"
        report += "BEST MODEL PER COIN:\n"
        report += "="*100 + "\n"

        best_models = self.best_model_per_coin()
        for coin in sorted(best_models.keys()):
            model_name, metrics = best_models[coin]
            report += f"{coin:10} → {model_name:15} (MAE: ${metrics['mae']:.4f})\n"

        report += "="*100 + "\n"

        return report

    def model_distribution(self) -> Dict[str, int]:
        """
        Count how many times each model is best per coin.

        Returns:
            Dict mapping model_name → count
        """
        if not self.results:
            return {}

        best_models = self.best_model_per_coin()
        distribution = {}

        for coin, (model_name, _) in best_models.items():
            distribution[model_name] = distribution.get(model_name, 0) + 1

        return distribution
