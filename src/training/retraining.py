"""
Automated retraining orchestrator with model evaluation and promotion logic.
Compares newly trained models against production models and auto-promotes if metrics improve >2%.
"""

import logging
from typing import Dict, Optional, Tuple
from datetime import datetime
import mlflow

logger = logging.getLogger(__name__)


class RetrainingOrchestrator:
    """Orchestrate model retraining with automatic promotion."""

    def __init__(self, improvement_threshold: float = 0.02):
        """
        Initialize orchestrator.

        Args:
            improvement_threshold: Minimum improvement percentage (default 2%)
        """
        self.improvement_threshold = improvement_threshold
        self.client = mlflow.MlflowClient()
        self.promotion_log = []

        logger.info(
            f"RetrainingOrchestrator initialized with {improvement_threshold*100}% "
            f"improvement threshold"
        )

    def get_production_model_metrics(
        self, coin_symbol: str, model_name: str
    ) -> Optional[Dict[str, float]]:
        """
        Get metrics from current production model.

        Args:
            coin_symbol: Cryptocurrency ticker
            model_name: Model type (RandomForest, ARIMA, LSTM)

        Returns:
            Dict with MAE, RMSE, MAPE or None if no production model
        """
        try:
            registry_name = f"{coin_symbol}-{model_name}"

            # Try to get production model
            try:
                prod_version = self.client.get_latest_versions(
                    name=registry_name,
                    stages=["Production"]
                )

                if not prod_version:
                    logger.info(f"No production model found for {registry_name}")
                    return None

                prod_run_id = prod_version[0].run_id
                prod_run = self.client.get_run(prod_run_id)

                metrics = prod_run.data.metrics

                logger.info(
                    f"Production model metrics for {registry_name}: "
                    f"MAE={metrics.get('mae', 'N/A')}"
                )

                return metrics

            except Exception as e:
                logger.warning(f"No production model exists for {registry_name}: {e}")
                return None

        except Exception as e:
            logger.error(f"Error getting production metrics: {e}")
            return None

    def calculate_improvement(
        self, prod_metrics: Dict[str, float], new_metrics: Dict[str, float]
    ) -> Tuple[float, bool]:
        """
        Calculate improvement percentage between models.
        Lower MAE is better, so improvement = (prod_mae - new_mae) / prod_mae.

        Args:
            prod_metrics: Production model metrics
            new_metrics: New model metrics

        Returns:
            (improvement_percentage, is_improved_bool)
        """
        if not prod_metrics or "mae" not in prod_metrics:
            logger.info("No production baseline, accepting new model")
            return 1.0, True  # Accept first model

        prod_mae = prod_metrics["mae"]
        new_mae = new_metrics["mae"]

        # Improvement: positive = lower error (better)
        improvement = (prod_mae - new_mae) / prod_mae

        is_improved = improvement >= self.improvement_threshold

        logger.info(
            f"Model comparison: "
            f"Prod MAE={prod_mae:.4f}, New MAE={new_mae:.4f}, "
            f"Improvement={improvement*100:.2f}%, Threshold={self.improvement_threshold*100}%"
        )

        return improvement, is_improved

    def promote_model(
        self,
        coin_symbol: str,
        model_name: str,
        run_id: str,
        new_metrics: Dict[str, float],
        improvement: float,
    ) -> bool:
        """
        Promote new model to Production stage in MLflow registry.

        Args:
            coin_symbol: Cryptocurrency ticker
            model_name: Model type
            run_id: MLflow run ID of new model
            new_metrics: Metrics of new model
            improvement: Improvement percentage

        Returns:
            True if promotion successful
        """
        try:
            registry_name = f"{coin_symbol}-{model_name}"

            # Register model if not already registered
            try:
                model_uri = f"runs:/{run_id}/model"
                version = mlflow.register_model(
                    model_uri=model_uri,
                    name=registry_name
                )
                version_number = version.version

                logger.info(
                    f"Registered new model version {version_number} "
                    f"for {registry_name}"
                )

            except Exception as e:
                if "Model already exists" in str(e):
                    # Get latest version
                    latest = self.client.get_latest_versions(name=registry_name)
                    if latest:
                        version_number = latest[0].version
                        logger.info(f"Model {registry_name} already registered, using version {version_number}")
                    else:
                        raise
                else:
                    raise

            # Archive old production model (if exists)
            try:
                prod_versions = self.client.get_latest_versions(
                    name=registry_name,
                    stages=["Production"]
                )

                for prod_version in prod_versions:
                    self.client.transition_model_version_stage(
                        name=registry_name,
                        version=prod_version.version,
                        stage="Archived",
                        archive_existing_versions=False
                    )

                    logger.info(
                        f"Archived production model version {prod_version.version} "
                        f"for {registry_name}"
                    )

            except Exception as e:
                logger.warning(f"Could not archive old model: {e}")

            # Transition new model to Production
            self.client.transition_model_version_stage(
                name=registry_name,
                version=str(version_number),
                stage="Production",
                archive_existing_versions=False
            )

            # Log promotion metadata
            self.client.update_model_version(
                name=registry_name,
                version=str(version_number),
                description=(
                    f"Auto-promoted v{version_number} - "
                    f"MAE={new_metrics['mae']:.4f}, "
                    f"Improvement={improvement*100:.2f}%"
                )
            )

            logger.info(
                f"✓ Promoted {registry_name} v{version_number} to Production "
                f"(MAE={new_metrics['mae']:.4f}, Improvement={improvement*100:.2f}%)"
            )

            self.promotion_log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "model": registry_name,
                "version": version_number,
                "action": "promoted",
                "improvement": improvement,
                "metrics": new_metrics,
            })

            return True

        except Exception as e:
            logger.error(f"Error promoting model: {e}", exc_info=True)
            return False

    def demote_model_on_failure(
        self, coin_symbol: str, model_name: str
    ) -> bool:
        """
        Fallback: demote production model if new model performs worse.
        Restore previous model from Archived stage.

        Args:
            coin_symbol: Cryptocurrency ticker
            model_name: Model type

        Returns:
            True if fallback successful
        """
        try:
            registry_name = f"{coin_symbol}-{model_name}"

            # Get archived versions
            archived_versions = self.client.get_latest_versions(
                name=registry_name,
                stages=["Archived"]
            )

            if not archived_versions:
                logger.warning(f"No archived models to restore for {registry_name}")
                return False

            # Restore most recent archived version
            archived_version = archived_versions[0]

            self.client.transition_model_version_stage(
                name=registry_name,
                version=archived_version.version,
                stage="Production",
                archive_existing_versions=False
            )

            logger.info(
                f"✗ Fallback: Restored {registry_name} v{archived_version.version} "
                f"to Production"
            )

            self.promotion_log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "model": registry_name,
                "version": archived_version.version,
                "action": "restored",
                "reason": "new_model_performed_worse",
            })

            return True

        except Exception as e:
            logger.error(f"Error in fallback: {e}", exc_info=True)
            return False

    def evaluate_and_promote_coin(
        self,
        coin_symbol: str,
        training_results: Dict
    ) -> Dict:
        """
        Evaluate trained models and promote best performer.

        Args:
            coin_symbol: Cryptocurrency ticker
            training_results: Dict with trained models and metrics

        Returns:
            Dict with promotion decisions and results
        """
        results = {
            "coin": coin_symbol,
            "promotions": [],
            "skipped": [],
        }

        if "models" not in training_results:
            logger.error(f"No models in training results for {coin_symbol}")
            return results

        # Evaluate each model type
        for model_name, model_result in training_results["models"].items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Evaluating {coin_symbol}-{model_name}")
            logger.info(f"{'='*60}")

            new_metrics = model_result.get("metrics", {})

            if not new_metrics:
                logger.warning(f"No metrics for {model_name}")
                results["skipped"].append(model_name)
                continue

            # Get production baseline
            prod_metrics = self.get_production_model_metrics(
                coin_symbol, model_name
            )

            # Calculate improvement
            improvement, is_improved = self.calculate_improvement(
                prod_metrics, new_metrics
            )

            if is_improved:
                # Promote new model
                run_id = model_result.get("run_id")
                if run_id:
                    success = self.promote_model(
                        coin_symbol, model_name, run_id, new_metrics, improvement
                    )

                    results["promotions"].append({
                        "model": model_name,
                        "status": "promoted" if success else "promotion_failed",
                        "improvement": improvement,
                        "metrics": new_metrics,
                    })
                else:
                    logger.warning(f"No run_id found for {model_name}")
                    results["skipped"].append(model_name)

            else:
                logger.info(
                    f"✗ Model {model_name} did not meet improvement threshold "
                    f"({improvement*100:.2f}% < {self.improvement_threshold*100}%)"
                )

                results["promotions"].append({
                    "model": model_name,
                    "status": "not_promoted",
                    "improvement": improvement,
                    "metrics": new_metrics,
                })

        return results

    def evaluate_and_promote_all(
        self, all_training_results: Dict
    ) -> Dict:
        """
        Evaluate and promote all trained models across all coins.

        Args:
            all_training_results: Dict with results for all coins

        Returns:
            Dict with promotion summary
        """
        logger.info("\n" + "="*80)
        logger.info("PHASE 11: AUTOMATED MODEL EVALUATION & PROMOTION")
        logger.info("="*80)

        promotion_summary = {
            "timestamp": datetime.utcnow().isoformat(),
            "coins_evaluated": 0,
            "total_models": 0,
            "promoted": 0,
            "not_promoted": 0,
            "results_by_coin": [],
        }

        if "coins_trained" not in all_training_results:
            logger.error("Invalid training results format")
            return promotion_summary

        # Evaluate each coin
        for coin_result in all_training_results["coins_trained"]:
            coin_symbol = coin_result["coin"]

            coin_eval = self.evaluate_and_promote_coin(coin_symbol, coin_result)

            promotion_summary["coins_evaluated"] += 1
            promotion_summary["total_models"] += len(coin_result.get("models", {}))
            promotion_summary["promoted"] += len(coin_eval.get("promotions", []))
            promotion_summary["results_by_coin"].append(coin_eval)

        # Print summary
        logger.info("\n" + "="*80)
        logger.info("PROMOTION SUMMARY")
        logger.info("="*80)
        logger.info(
            f"Coins evaluated: {promotion_summary['coins_evaluated']}, "
            f"Total models: {promotion_summary['total_models']}, "
            f"Promoted: {promotion_summary['promoted']}"
        )
        logger.info(f"Promotion log: {len(self.promotion_log)} entries")

        return promotion_summary


def main():
    """Main entry point for retraining orchestrator."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    from src.training.train_all_models import TrainingOrchestrator

    # Train all models
    logger.info("Starting model training...")
    training_orchestrator = TrainingOrchestrator()
    training_results = training_orchestrator.train_all()

    # Evaluate and promote
    logger.info("Starting model evaluation and promotion...")
    retraining_orchestrator = RetrainingOrchestrator(improvement_threshold=0.02)
    promotion_results = retraining_orchestrator.evaluate_and_promote_all(training_results)

    logger.info("\n" + "="*80)
    logger.info("RETRAINING PHASE COMPLETE")
    logger.info("="*80)

    return promotion_results


if __name__ == "__main__":
    main()
