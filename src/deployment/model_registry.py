"""
MLflow Model Registry management for trained cryptocurrency prediction models.
"""

import logging
from typing import Optional, List, Dict
import mlflow
from mlflow.entities.model_registry import ModelVersion

logger = logging.getLogger(__name__)

class ModelRegistry:
    """Manage ML model versioning and deployment stages."""

    def __init__(self):
        self.client = mlflow.MlflowClient()

    def register_model(
        self,
        coin_symbol: str,
        model_name: str,
        run_id: str,
        artifact_path: str = "model"
    ) -> Optional[ModelVersion]:
        """
        Register trained model in MLflow registry.

        Args:
            coin_symbol: Cryptocurrency ticker (BTC, ETH, etc)
            model_name: Model type (RandomForest, ARIMA, LSTM)
            run_id: MLflow run ID
            artifact_path: Path to model artifact in run

        Returns:
            ModelVersion object or None
        """
        try:
            # Model registry name format: {COIN}-{MODEL}
            registry_name = f"{coin_symbol}-{model_name}"

            # Construct model URI
            model_uri = f"runs:/{run_id}/{artifact_path}"

            # Register model
            version = mlflow.register_model(
                model_uri=model_uri,
                name=registry_name
            )

            logger.info(
                f"Registered {registry_name} v{version.version} "
                f"(Status: {version.status})"
            )

            return version

        except mlflow.exceptions.MlflowException as e:
            if "already exists" in str(e):
                logger.info(f"Model {registry_name} already registered")
                return None
            else:
                logger.error(f"Error registering model: {e}")
                raise

    def promote_model(
        self,
        coin_symbol: str,
        model_name: str,
        version: int,
        stage: str = "Production"
    ) -> bool:
        """
        Promote model to a new stage (Staging → Production).

        Args:
            coin_symbol: Cryptocurrency ticker
            model_name: Model type
            version: Model version number
            stage: Target stage (Staging, Production, Archived)

        Returns:
            True if successful
        """
        try:
            registry_name = f"{coin_symbol}-{model_name}"

            self.client.transition_model_version_stage(
                name=registry_name,
                version=version,
                stage=stage
            )

            logger.info(
                f"Promoted {registry_name} v{version} to {stage}"
            )

            return True

        except Exception as e:
            logger.error(f"Error promoting model: {e}")
            return False

    def get_latest_model(
        self,
        coin_symbol: str,
        model_name: str,
        stage: str = "Production"
    ) -> Optional[ModelVersion]:
        """
        Get latest model version in specified stage.

        Args:
            coin_symbol: Cryptocurrency ticker
            model_name: Model type
            stage: Model stage (Production, Staging, etc)

        Returns:
            ModelVersion or None
        """
        try:
            registry_name = f"{coin_symbol}-{model_name}"

            # Get latest version in stage
            versions = self.client.get_latest_versions(
                name=registry_name,
                stages=[stage]
            )

            if not versions:
                logger.warning(f"No model found for {registry_name} in stage {stage}")
                return None

            model_version = versions[0]
            logger.info(
                f"Retrieved {registry_name} v{model_version.version} "
                f"from {stage}"
            )

            return model_version

        except Exception as e:
            logger.warning(f"Error retrieving model: {e}")
            return None

    def list_models(self) -> List[str]:
        """
        List all registered models.

        Returns:
            List of model registry names
        """
        try:
            # Try new MLflow API first
            try:
                registered_models = self.client.search_registered_models()
            except AttributeError:
                # Fallback to older API if new one not available
                registered_models = self.client.list_registered_models()

            model_names = [model.name for model in registered_models]

            logger.info(f"Found {len(model_names)} registered models")

            return model_names

        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []

    def get_model_details(self, registry_name: str) -> Optional[Dict]:
        """
        Get details about a registered model.

        Args:
            registry_name: Model registry name (e.g., BTC-RandomForest)

        Returns:
            Dict with model metadata or None
        """
        try:
            model = self.client.get_registered_model(registry_name)

            details = {
                "name": model.name,
                "creation_timestamp": model.creation_timestamp,
                "last_updated_timestamp": model.last_updated_timestamp,
                "versions": []
            }

            for version in model.latest_versions:
                version_info = {
                    "version": version.version,
                    "stage": version.current_stage,
                    "run_id": version.run_id,
                    "status": version.status,
                }
                details["versions"].append(version_info)

            logger.info(f"Retrieved details for {registry_name}")

            return details

        except Exception as e:
            logger.error(f"Error getting model details: {e}")
            return None
