"""
Core model training runner for the final MLOps pipeline.

This trains only the main production-ready regression models:
1. Linear Regression
2. Random Forest
3. XGBoost

It trains these models for the selected 10 cryptocurrencies only.
ARIMA and LSTM are kept as optional experimental models, but they are not
included in the main final pipeline because they are heavier and slower.
"""

import logging
from typing import Dict, List

import mlflow
import yaml
from sqlalchemy import bindparam, text

from src.coins import SELECTED_COIN_SYMBOLS
from src.database.connection import get_db_context
from src.training.mlflow_utils import setup_mlflow_tracking, initialize_experiment
from src.training.train_linear_regression import LinearRegressionTrainer
from src.training.train_random_forest import RandomForestTrainer
from src.training.train_xgboost import XGBoostTrainer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def load_config(config_file: str = "config/ml_models.yaml") -> Dict:
    """Load model hyperparameters from YAML config."""
    try:
        with open(config_file, "r") as file:
            return yaml.safe_load(file)
    except FileNotFoundError:
        logger.warning("Config file not found. Using default parameters.")
        return {
            "linear_regression": {"fit_intercept": True, "positive": False},
            "random_forest": {
                "n_estimators": 100,
                "max_depth": 15,
                "min_samples_split": 10,
                "random_state": 42,
            },
            "xgboost": {
                "n_estimators": 200,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "random_state": 42,
                "n_jobs": -1,
            },
        }


def get_selected_coins() -> List[Dict]:
    """Fetch selected coin IDs from MariaDB."""
    with get_db_context() as session:
        rows = session.execute(
            text("""
                SELECT coin_id, symbol
                FROM crypto_mlops.dim_coin
                WHERE symbol IN :symbols
                ORDER BY symbol
            """).bindparams(bindparam("symbols", expanding=True)),
            {"symbols": SELECTED_COIN_SYMBOLS},
        ).fetchall()

    coins = [{"coin_id": row[0], "symbol": row[1]} for row in rows]
    return coins


def train_models_for_coin(coin_id: int, symbol: str, config: Dict) -> Dict:
    """Train Linear Regression, Random Forest, and XGBoost for one coin."""
    logger.info("=" * 80)
    logger.info("Training core models for %s", symbol)
    logger.info("=" * 80)

    experiment_id = initialize_experiment(symbol)
    mlflow.set_experiment(experiment_id=experiment_id)

    trainers = [
        (
            "LinearRegression",
            LinearRegressionTrainer(
                coin_id=coin_id,
                coin_symbol=symbol,
                config=config.get("linear_regression", {}),
            ),
        ),
        (
            "RandomForest",
            RandomForestTrainer(
                coin_id=coin_id,
                coin_symbol=symbol,
                config=config.get("random_forest", {}),
            ),
        ),
        (
            "XGBoost",
            XGBoostTrainer(
                coin_id=coin_id,
                coin_symbol=symbol,
                config=config.get("xgboost", {}),
            ),
        ),
    ]

    coin_results = {
        "symbol": symbol,
        "models": {},
        "best_model": None,
        "best_r2_score": None,
    }

    for model_name, trainer in trainers:
        logger.info("Training %s for %s", model_name, symbol)

        success, result = trainer.train_and_evaluate()

        coin_results["models"][model_name] = {
            "success": success,
            "metrics": result.get("metrics", {}),
            "model_path": result.get("model_path"),
            "run_id": result.get("run_id"),
        }

        if success:
            r2 = result.get("metrics", {}).get("r2_score")

            if r2 is not None:
                if (
                    coin_results["best_r2_score"] is None
                    or r2 > coin_results["best_r2_score"]
                ):
                    coin_results["best_r2_score"] = r2
                    coin_results["best_model"] = model_name

    logger.info(
        "Best model for %s: %s with R2=%s",
        symbol,
        coin_results["best_model"],
        coin_results["best_r2_score"],
    )

    return coin_results


def main() -> bool:
    """Train core models for all selected coins."""
    logger.info("Starting core model training pipeline")

    if not setup_mlflow_tracking():
        logger.warning("MLflow setup failed. Training will continue, but tracking may fail.")

    config = load_config()
    coins = get_selected_coins()

    if not coins:
        logger.error("No selected coins found in database.")
        return False

    logger.info("Coins selected for training: %s", [coin["symbol"] for coin in coins])

    all_results = []

    for coin in coins:
        result = train_models_for_coin(
            coin_id=coin["coin_id"],
            symbol=coin["symbol"],
            config=config,
        )
        all_results.append(result)

    logger.info("=" * 80)
    logger.info("Core training summary")
    logger.info("=" * 80)

    failed_models = []

    for result in all_results:
        logger.info(
            "%s best model: %s | best R2: %s",
            result["symbol"],
            result["best_model"],
            result["best_r2_score"],
        )

        for model_name, model_result in result["models"].items():
            if not model_result.get("success"):
                failed_models.append(f"{result['symbol']}-{model_name}")

    if failed_models:
        logger.error("Some model trainings failed: %s", failed_models)
        return False

    logger.info("Core model training pipeline completed successfully")
    return True


if __name__ == "__main__":
    main()
