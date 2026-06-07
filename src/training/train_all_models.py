"""
Orchestrate training of all ML models for all cryptocurrencies.
Trains 50 models total: 5 models × 10 coins.
Integrates with MLflow for experiment tracking and model registry.
"""

import logging
import yaml
import mlflow
from pathlib import Path
from typing import Dict, List
from sqlalchemy import bindparam, text

from src.coins import SELECTED_COIN_SYMBOLS
from src.database.connection import get_db_context
from src.training.train_linear_regression import LinearRegressionTrainer
from src.training.train_random_forest import RandomForestTrainer
from src.training.train_xgboost import XGBoostTrainer
from src.training.train_arima import ARIMATrainer
from src.training.train_lstm import LSTMTrainer
from src.evaluation.model_comparison import ModelComparison
from src.training.mlflow_utils import setup_mlflow_tracking, initialize_experiment

logger = logging.getLogger(__name__)

class TrainingOrchestrator:
    """Orchestrate ML model training for all coins."""

    def __init__(self, config_file: str = "config/ml_models.yaml"):
        """
        Initialize orchestrator.

        Args:
            config_file: Path to hyperparameter config file
        """
        # Setup MLflow tracking
        if not setup_mlflow_tracking():
            logger.warning("MLflow setup failed, continuing without tracking")

        self.config = self._load_config(config_file)
        self.coins = self._get_coins()
        self.comparison = ModelComparison()

        logger.info(f"TrainingOrchestrator initialized with {len(self.coins)} coins")

    def _load_config(self, config_file: str) -> Dict:
        """Load hyperparameter configuration from YAML."""
        try:
            with open(config_file, "r") as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded config from {config_file}")
            return config
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_file}. Using defaults.")
            return {
                "random_forest": {"n_estimators": 100, "max_depth": 15},
                "linear_regression": {"fit_intercept": True},
                "xgboost": {"n_estimators": 200, "max_depth": 4},
                "arima": {"order": [5, 1, 2]},
                "lstm": {"lookback": 30, "lstm_units": 64},
            }

    def _get_coins(self) -> List[Dict]:
        """Get list of top 10 cryptocurrencies from database."""
        try:
            with get_db_context() as session:
                result = session.execute(
                    text("""
                        SELECT coin_id, symbol FROM crypto_mlops.dim_coin
                        WHERE symbol IN :symbols
                        ORDER BY symbol
                    """)
                    .bindparams(bindparam("symbols", expanding=True)),
                    {"symbols": SELECTED_COIN_SYMBOLS},
                ).fetchall()

                coins = [{"id": row[0], "symbol": row[1]} for row in result]
                logger.info(f"Loaded {len(coins)} coins from database")
                return coins

        except Exception as e:
            logger.error(f"Error loading coins: {e}")
            return []

    def train_coin(self, coin_id: int, coin_symbol: str) -> Dict:
        """
        Train all 3 models for a single coin.
        Sets up MLflow experiment per coin.

        Args:
            coin_id: Database coin_id
            coin_symbol: Coin ticker

        Returns:
            Dict with results for all 3 models
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"Training models for {coin_symbol}")
        logger.info(f"{'='*80}")

        # Initialize MLflow experiment per coin
        try:
            experiment_id = initialize_experiment(coin_symbol)
            mlflow.set_experiment(experiment_id=experiment_id)
            logger.info(f"Set MLflow experiment: {coin_symbol}-training-v1")
        except Exception as e:
            logger.warning(f"Could not initialize MLflow experiment: {e}")

        results = {
            "coin": coin_symbol,
            "models": {}
        }

        trainers = [
            ("LinearRegression", LinearRegressionTrainer, "linear_regression"),
            ("RandomForest", RandomForestTrainer, "random_forest"),
            ("XGBoost", XGBoostTrainer, "xgboost"),
            ("ARIMA", ARIMATrainer, "arima"),
            ("LSTM", LSTMTrainer, "lstm"),
        ]

        for idx, (model_name, trainer_cls, config_key) in enumerate(trainers, 1):
            logger.info(f"\n[{idx}/{len(trainers)}] Training {model_name} for {coin_symbol}...")
            try:
                trainer = trainer_cls(
                    coin_id,
                    coin_symbol,
                    self.config.get(config_key, {}),
                )
                success, model_result = trainer.train_and_evaluate()

                if success:
                    results["models"][model_name] = model_result
                    self.comparison.add_result(
                        coin_symbol,
                        model_name,
                        model_result["metrics"],
                        model_result["train_rows"],
                        model_result["test_rows"],
                    )
                    logger.info(f"{model_name} training complete")
                else:
                    logger.error(f"{model_name} training failed")

            except Exception as e:
                logger.error(f"Error training {model_name}: {e}", exc_info=True)

        return results

    def train_all(self) -> Dict:
        """
        Train all models for all coins.

        Returns:
            Dict with results for all coins and summary
        """
        logger.info("\n" + "="*80)
        logger.info("PHASE 6: ML MODEL TRAINING ORCHESTRATION")
        logger.info(f"Training {5 * len(self.coins)} models (5 models × {len(self.coins)} coins)")
        logger.info("="*80)

        all_results = []

        for i, coin in enumerate(self.coins, 1):
            logger.info(f"\n[Coin {i}/{len(self.coins)}] {coin['symbol']}")

            coin_results = self.train_coin(coin["id"], coin["symbol"])
            all_results.append(coin_results)

        # Print summary
        logger.info(self.comparison.summary_report())

        return {
            "total_coins": len(self.coins),
            "coins_trained": all_results,
            "comparison": self.comparison.comparison_table().to_dict("records"),
            "best_models": self.comparison.best_model_per_coin(),
            "model_distribution": self.comparison.model_distribution(),
        }

def main():
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Initialize and run orchestrator
    orchestrator = TrainingOrchestrator()

    results = orchestrator.train_all()

    # Print final summary
    logger.info("\n" + "="*80)
    logger.info("TRAINING SUMMARY")
    logger.info("="*80)
    logger.info(f"Total coins: {results['total_coins']}")
    logger.info(f"Coins trained: {len(results['coins_trained'])}")

    logger.info("\nBest Model Distribution:")
    for model_name, count in results['model_distribution'].items():
        logger.info(f"  {model_name}: {count} coins")

    logger.info("\n" + "="*80)
    logger.info("PHASE 6 COMPLETE: All models trained and evaluated")
    logger.info("="*80)

if __name__ == "__main__":
    main()
