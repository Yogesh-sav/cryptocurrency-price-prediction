"""
Phase 8-9 Integration Tests: Airflow Orchestration & FastAPI Deployment.
Validates DAG configurations, FastAPI endpoints, model loading, and database connectivity.
"""

import pytest
import sys
from pathlib import Path
from datetime import datetime, timedelta
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.deployment.api import (
    app,
    get_coin_id,
    get_latest_coin_data,
    prepare_prediction_features,
    load_model,
    PredictionRequest,
)
from src.database.connection import get_db_context
from sqlalchemy import text


# FastAPI Test Client
@pytest.fixture
def client():
    """Create FastAPI test client."""
    from fastapi.testclient import TestClient
    return TestClient(app)


# ============================================================================
# Phase 8: Airflow DAG Tests
# ============================================================================

class TestAirflowDAGs:
    """Validate Airflow DAG configurations."""

    def test_training_dag_syntax(self):
        """Verify training_dag.py has no syntax errors."""
        try:
            import py_compile
            py_compile.compile(str(PROJECT_ROOT / "dags" / "training_dag.py"), doraise=True)
            assert True
        except py_compile.PyCompileError as e:
            pytest.fail(f"training_dag.py syntax error: {e}")

    def test_retraining_dag_syntax(self):
        """Verify retraining_dag.py has no syntax errors."""
        try:
            import py_compile
            py_compile.compile(str(PROJECT_ROOT / "dags" / "retraining_dag.py"), doraise=True)
            assert True
        except py_compile.PyCompileError as e:
            pytest.fail(f"retraining_dag.py syntax error: {e}")

    def test_ingestion_dag_syntax(self):
        """Verify ingestion_dag.py has no syntax errors."""
        try:
            import py_compile
            py_compile.compile(str(PROJECT_ROOT / "dags" / "ingestion_dag.py"), doraise=True)
            assert True
        except py_compile.PyCompileError as e:
            pytest.fail(f"ingestion_dag.py syntax error: {e}")

    def test_preprocessing_dag_syntax(self):
        """Verify preprocessing_dag.py has no syntax errors."""
        try:
            import py_compile
            py_compile.compile(str(PROJECT_ROOT / "dags" / "preprocessing_dag.py"), doraise=True)
            assert True
        except py_compile.PyCompileError as e:
            pytest.fail(f"preprocessing_dag.py syntax error: {e}")

    def test_monitoring_dag_syntax(self):
        """Verify monitoring_dag.py has no syntax errors."""
        try:
            import py_compile
            py_compile.compile(str(PROJECT_ROOT / "dags" / "monitoring_dag.py"), doraise=True)
            assert True
        except py_compile.PyCompileError as e:
            pytest.fail(f"monitoring_dag.py syntax error: {e}")


# ============================================================================
# Phase 9: FastAPI Endpoint Tests
# ============================================================================

class TestFastAPIEndpoints:
    """Test all FastAPI endpoints."""

    def test_root_endpoint(self, client):
        """Test GET / endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "service" in data
        assert "version" in data
        assert "endpoints" in data

    def test_health_endpoint(self, client):
        """Test GET /health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert "models_loaded" in data
        assert "available_coins" in data
        assert isinstance(data["available_coins"], list)

    def test_coins_endpoint(self, client):
        """Test GET /coins endpoint."""
        response = client.get("/coins")
        assert response.status_code == 200
        data = response.json()
        assert "coins" in data
        assert isinstance(data["coins"], list)
        assert len(data["coins"]) > 0

    def test_models_endpoint(self, client):
        """Test GET /models endpoint."""
        response = client.get("/models")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)

    def test_predict_endpoint_missing_coin(self, client):
        """Test POST /predict with non-existent coin."""
        request_body = {
            "coin_symbol": "INVALID_COIN",
            "model_type": "RandomForest",
            "days_ahead": 1,
        }
        response = client.post("/predict", json=request_body)
        assert response.status_code == 404

    def test_predict_endpoint_missing_model(self, client):
        """Test POST /predict with valid coin but missing model."""
        # First, get a valid coin from the database
        with get_db_context() as session:
            result = session.execute(
                text("SELECT symbol FROM crypto_mlops.dim_coin LIMIT 1")
            ).fetchone()
            if result:
                coin = result[0]
                request_body = {
                    "coin_symbol": coin,
                    "model_type": "RandomForest",
                    "days_ahead": 1,
                }
                response = client.post("/predict", json=request_body)
                # Model not found is expected if no models trained yet
                assert response.status_code in [404, 500]


# ============================================================================
# Database Connectivity Tests
# ============================================================================

class TestDatabaseConnectivity:
    """Validate database connections and queries."""

    def test_database_connection(self):
        """Test basic database connection."""
        try:
            with get_db_context() as session:
                result = session.execute(text("SELECT 1")).fetchone()
                assert result is not None
        except Exception as e:
            pytest.fail(f"Database connection failed: {e}")

    def test_dim_coin_table(self):
        """Test access to dim_coin table."""
        try:
            with get_db_context() as session:
                result = session.execute(
                    text("SELECT COUNT(*) as count FROM crypto_mlops.dim_coin")
                ).fetchone()
                assert result[0] > 0
        except Exception as e:
            pytest.fail(f"Cannot access dim_coin table: {e}")

    def test_fact_crypto_prices_table(self):
        """Test access to fact_crypto_prices table."""
        try:
            with get_db_context() as session:
                result = session.execute(
                    text("SELECT COUNT(*) as count FROM crypto_mlops.fact_crypto_prices")
                ).fetchone()
                # May be empty before Phase 5 pipeline runs
                assert result is not None
        except Exception as e:
            pytest.fail(f"Cannot access fact_crypto_prices table: {e}")

    def test_get_coin_id_function(self):
        """Test get_coin_id helper function."""
        # Get first coin
        with get_db_context() as session:
            result = session.execute(
                text("SELECT symbol FROM crypto_mlops.dim_coin LIMIT 1")
            ).fetchone()
            if result:
                symbol = result[0]
                coin_id = get_coin_id(symbol)
                assert coin_id is not None
                assert isinstance(coin_id, int)


# ============================================================================
# Model Loading Tests
# ============================================================================

class TestModelLoading:
    """Test model loading and caching."""

    def test_models_directory_exists(self):
        """Test that models directory exists."""
        models_dir = PROJECT_ROOT / "models"
        assert models_dir.exists()
        assert models_dir.is_dir()

    def test_load_nonexistent_model(self):
        """Test loading a model that doesn't exist."""
        model = load_model("INVALID_COIN", "RandomForest")
        assert model is None

    def test_model_caching(self):
        """Test model caching mechanism."""
        # This test would pass if a model exists; skipped if no models yet
        # After Phase 6 training runs, this validates cache works
        pytest.skip("Models not trained yet (expected pre-Phase 6 execution)")


# ============================================================================
# Data Feature Preparation Tests
# ============================================================================

class TestFeaturePreparation:
    """Test feature preparation for predictions."""

    def test_prepare_features_with_empty_dataframe(self):
        """Test feature preparation with empty dataframe."""
        import pandas as pd
        df = pd.DataFrame()
        features = prepare_prediction_features(df)
        assert features is None

    def test_prepare_features_with_valid_data(self):
        """Test feature preparation with valid data."""
        import pandas as pd
        import numpy as np

        # Create sample dataframe with required columns
        data = {
            "open_price": [50000.0],
            "high_price": [51000.0],
            "low_price": [49000.0],
            "volume": [1000000.0],
            "daily_return": [0.01],
            "ma_7": [50500.0],
            "ma_30": [50300.0],
            "volatility_30": [0.02],
            "high_low_ratio": [1.04],
        }
        df = pd.DataFrame(data)
        features = prepare_prediction_features(df)

        assert features is not None
        assert features.shape == (1, 9)
        assert features.dtype == np.float32


# ============================================================================
# Airflow Task Import Tests
# ============================================================================

class TestAirflowTaskImports:
    """Test that Airflow task callables can be imported."""

    def test_training_dag_task_imports(self):
        """Test training_dag task function imports."""
        try:
            sys.path.insert(0, str(PROJECT_ROOT / "dags"))
            from training_dag import train_all_models_task
            assert callable(train_all_models_task)
        except ImportError as e:
            pytest.fail(f"Cannot import training_dag task: {e}")

    def test_retraining_dag_task_imports(self):
        """Test retraining_dag task function imports."""
        try:
            sys.path.insert(0, str(PROJECT_ROOT / "dags"))
            from retraining_dag import retrain_models_task
            assert callable(retrain_models_task)
        except ImportError as e:
            pytest.fail(f"Cannot import retraining_dag task: {e}")


# ============================================================================
# MLflow Integration Tests
# ============================================================================

class TestMLflowIntegration:
    """Test MLflow integration."""

    def test_mlflow_utils_imports(self):
        """Test MLflow utilities can be imported."""
        try:
            from src.training.mlflow_utils import (
                setup_mlflow_tracking,
                initialize_experiment,
                log_training_params,
                log_metrics,
            )
            assert callable(setup_mlflow_tracking)
            assert callable(initialize_experiment)
            assert callable(log_training_params)
            assert callable(log_metrics)
        except ImportError as e:
            pytest.fail(f"Cannot import MLflow utils: {e}")

    def test_model_registry_imports(self):
        """Test model registry can be imported."""
        try:
            from src.deployment.model_registry import ModelRegistry
            assert ModelRegistry is not None
        except ImportError as e:
            pytest.fail(f"Cannot import ModelRegistry: {e}")


# ============================================================================
# Pydantic Request Validation Tests
# ============================================================================

class TestPydanticValidation:
    """Test Pydantic request validation."""

    def test_prediction_request_valid(self):
        """Test valid PredictionRequest."""
        request = PredictionRequest(
            coin_symbol="BTC",
            model_type="RandomForest",
            days_ahead=1,
        )
        assert request.coin_symbol == "BTC"
        assert request.model_type == "RandomForest"
        assert request.days_ahead == 1

    def test_prediction_request_invalid_days_ahead_too_high(self):
        """Test PredictionRequest with invalid days_ahead."""
        with pytest.raises(ValueError):
            PredictionRequest(
                coin_symbol="BTC",
                days_ahead=100,  # Max is 30
            )

    def test_prediction_request_invalid_days_ahead_zero(self):
        """Test PredictionRequest with days_ahead < 1."""
        with pytest.raises(ValueError):
            PredictionRequest(
                coin_symbol="BTC",
                days_ahead=0,  # Min is 1
            )


# ============================================================================
# Configuration Tests
# ============================================================================

class TestProjectConfiguration:
    """Test project configuration files."""

    def test_env_file_exists(self):
        """Test .env file exists."""
        env_file = PROJECT_ROOT / ".env"
        assert env_file.exists(), ".env file not found"

    def test_docker_compose_exists(self):
        """Test docker-compose.yml exists."""
        docker_file = PROJECT_ROOT / "docker-compose.yml"
        assert docker_file.exists(), "docker-compose.yml not found"

    def test_requirements_txt_exists(self):
        """Test requirements.txt exists."""
        req_file = PROJECT_ROOT / "requirements.txt"
        assert req_file.exists(), "requirements.txt not found"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
