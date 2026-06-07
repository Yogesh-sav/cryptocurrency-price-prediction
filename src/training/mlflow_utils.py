"""
MLflow utilities for experiment tracking, metrics logging, and model registry management.
"""

import logging
import os
from typing import Dict, Optional, Tuple
import mlflow
from mlflow.entities import RunStatus

logger = logging.getLogger(__name__)

def setup_mlflow_tracking():
    """
    Initialize MLflow tracking with environment variables.
    Called once at startup.
    """
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000"
    )

    try:
        mlflow.set_tracking_uri(tracking_uri)
        logger.info(f"MLflow tracking URI set to: {tracking_uri}")

        # Test connection
        client = mlflow.MlflowClient()
        experiments = client.search_experiments()
        logger.info(f"MLflow connected. Found {len(experiments)} existing experiments.")

        return True

    except Exception as e:
        logger.error(f"Failed to setup MLflow tracking: {e}")
        return False

def initialize_experiment(coin_symbol: str, version: str = "v1") -> str:
    """
    Initialize or get MLflow experiment for a coin.

    Args:
        coin_symbol: Cryptocurrency ticker (BTC, ETH, etc)
        version: Experiment version (default v1)

    Returns:
        Experiment ID
    """
    experiment_name = f"{coin_symbol}-training-{version}"

    try:
        # Try to get existing experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)

        if experiment:
            logger.info(f"Using existing experiment: {experiment_name}")
            return experiment.experiment_id
        else:
            # Create new experiment
            experiment_id = mlflow.create_experiment(experiment_name)
            logger.info(f"Created experiment: {experiment_name} (ID: {experiment_id})")
            return experiment_id

    except Exception as e:
        logger.error(f"Error initializing experiment: {e}")
        raise

def log_training_params(model_name: str, config: Dict) -> None:
    """
    Log model hyperparameters to MLflow.

    Args:
        model_name: Model type (RandomForest, ARIMA, LSTM)
        config: Hyperparameter dictionary
    """
    try:
        # Flatten nested dictionaries for MLflow (has limitations on nested params)
        params = {
            "model_name": model_name,
        }

        # Add model-specific params
        for key, value in config.items():
            # Convert lists/complex types to strings for MLflow
            if isinstance(value, (list, dict)):
                params[key] = str(value)
            else:
                params[key] = value

        mlflow.log_params(params)
        logger.info(f"Logged {len(params)} parameters to MLflow")

    except Exception as e:
        logger.error(f"Error logging parameters: {e}")
        raise

def log_metrics(metrics: Dict[str, float]) -> None:
    """
    Log model evaluation metrics to MLflow.

    Args:
        metrics: Dict with MAE, RMSE, MAPE, directional_accuracy
    """
    try:
        mlflow.log_metrics(metrics)
        logger.info(f"Logged {len(metrics)} metrics to MLflow")

    except Exception as e:
        logger.error(f"Error logging metrics: {e}")
        raise

def log_model_artifact(
    model_path: str,
    artifact_name: Optional[str] = None
) -> None:
    """
    Log model file as artifact to MLflow.

    Args:
        model_path: Path to saved model file
        artifact_name: Optional custom artifact name
    """
    try:
        if not os.path.exists(model_path):
            logger.warning(f"Model file not found: {model_path}")
            return

        artifact_path = artifact_name or "model"
        mlflow.log_artifact(model_path, artifact_path=artifact_path)
        logger.info(f"Logged artifact: {model_path} under {artifact_path}/")

    except Exception as e:
        logger.error(f"Error logging artifact: {e}")
        raise

def register_model(
    coin_symbol: str,
    model_name: str,
    run_id: str,
    model_uri: str,
    version_description: str = ""
) -> Optional[str]:
    """
    Register model in MLflow model registry.

    Args:
        coin_symbol: Cryptocurrency ticker
        model_name: Model type (RandomForest, ARIMA, LSTM)
        run_id: MLflow run ID
        model_uri: URI to model artifact (run://{run_id}/path)
        version_description: Optional description

    Returns:
        Model version if successful, None otherwise
    """
    try:
        model_registry_name = f"{coin_symbol}-{model_name}"

        # Register model
        version = mlflow.register_model(
            model_uri=model_uri,
            name=model_registry_name
        )

        logger.info(
            f"Registered model: {model_registry_name} "
            f"(Version: {version.version}, Stage: {version.current_stage})"
        )

        # Log additional metadata
        client = mlflow.MlflowClient()
        client.update_model_version(
            name=model_registry_name,
            version=version.version,
            description=version_description or f"v{version.version} - {model_name}"
        )

        return str(version.version)

    except Exception as e:
        logger.warning(f"Could not register model (may already exist): {e}")
        return None

def get_best_run_for_coin(coin_symbol: str) -> Optional[Tuple[str, Dict]]:
    """
    Get best performing run for a coin (by lowest MAE).

    Args:
        coin_symbol: Cryptocurrency ticker

    Returns:
        Tuple of (run_id, metrics_dict) or None
    """
    try:
        experiment_name = f"{coin_symbol}-training-v1"
        experiment = mlflow.get_experiment_by_name(experiment_name)

        if not experiment:
            logger.warning(f"Experiment not found: {experiment_name}")
            return None

        # Search runs, order by MAE
        client = mlflow.MlflowClient()
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.mae ASC"],
            max_results=1
        )

        if not runs:
            logger.warning(f"No runs found for {coin_symbol}")
            return None

        best_run = runs[0]
        metrics = best_run.data.metrics

        logger.info(
            f"Best run for {coin_symbol}: {best_run.info.run_name} "
            f"(MAE: {metrics.get('mae', 'N/A')})"
        )

        return (best_run.info.run_id, metrics)

    except Exception as e:
        logger.error(f"Error getting best run: {e}")
        return None

def get_model_uri(coin_symbol: str, version: int = 1) -> Optional[str]:
    """
    Get registered model URI for deployment.

    Args:
        coin_symbol: Cryptocurrency ticker
        version: Model version (default 1 = latest)

    Returns:
        Model URI or None
    """
    try:
        model_name = f"{coin_symbol}-RandomForest"  # Default to best model

        client = mlflow.MlflowClient()
        model_version = client.get_model_version(name=model_name, version=str(version))

        uri = f"models:/{model_name}/{version}"
        logger.info(f"Retrieved model URI: {uri}")

        return uri

    except Exception as e:
        logger.warning(f"Could not retrieve model URI: {e}")
        return None

def end_run(status: str = "FINISHED") -> None:
    """
    End current MLflow run.

    Args:
        status: Run status (FINISHED, FAILED)
    """
    try:
        mlflow.end_run(status=status)
        logger.info(f"MLflow run ended with status: {status}")

    except Exception as e:
        logger.error(f"Error ending run: {e}")

def log_training_summary(
    coin_symbol: str,
    results: Dict,
    duration_seconds: float
) -> None:
    """
    Log high-level training summary to MLflow.

    Args:
        coin_symbol: Cryptocurrency ticker
        results: Training results dict
        duration_seconds: Training duration in seconds
    """
    try:
        mlflow.log_metrics({
            "training_duration_seconds": duration_seconds,
        })

        # Log which models were trained
        if "models" in results:
            mlflow.log_param("models_trained", str(list(results["models"].keys())))

        logger.info(f"Logged training summary for {coin_symbol}")

    except Exception as e:
        logger.error(f"Error logging summary: {e}")
