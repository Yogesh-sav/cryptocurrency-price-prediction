"""
Airflow DAG for cryptocurrency ML model training pipeline.
Trains all configured models for the selected 10 coins with MLflow tracking.
"""

import logging
import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_ROOT = os.getenv("PROJECT_ROOT", "/home/airflow")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(PROJECT_ROOT)

logger = logging.getLogger(__name__)

def train_all_models_task(**context):
    """Task to train all ML models."""
    from src.training.train_all_models import TrainingOrchestrator

    logger.info("Starting training orchestration...")

    orchestrator = TrainingOrchestrator()
    results = orchestrator.train_all()

    logger.info("Training orchestration complete")
    if not results.get("coins_trained"):
        raise RuntimeError("No models were trained")
    return results

# Default DAG arguments
default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "start_date": datetime(2026, 6, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# Define DAG
with DAG(
    "training_pipeline",
    default_args=default_args,
    description="Train all cryptocurrency prediction models",
    schedule=None,
    catchup=False,
    tags=["mlops", "training"],
) as dag:

    train_task = PythonOperator(
        task_id="train_all_models",
        python_callable=train_all_models_task,
        pool="default_pool",
        pool_slots=1,
    )

    train_task
