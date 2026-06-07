"""
Airflow DAG for automatic model retraining every 15 days.
Evaluates new models and promotes if metrics improve >2%.
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import logging
import os
import sys

PROJECT_ROOT = os.getenv("PROJECT_ROOT", "/home/airflow")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(PROJECT_ROOT)


logger = logging.getLogger(__name__)

def retrain_models_task(**context):
    """Task to retrain models and evaluate for promotion."""
    from src.pipeline.etl_orchestrator import ETLPipeline
    from src.training.train_all_models import TrainingOrchestrator
    from src.training.retraining import RetrainingOrchestrator

    logger.info("Starting automated ETL before retraining...")
    etl_success = ETLPipeline().run()
    if not etl_success:
        raise RuntimeError("ETL failed before retraining")

    logger.info("Starting automated model retraining...")

    # Step 1: Train all configured models
    training_orchestrator = TrainingOrchestrator()
    training_results = training_orchestrator.train_all()

    logger.info("Model training complete. Starting evaluation and promotion...")

    # Step 2: Evaluate and promote models with 2% improvement threshold
    retraining_orchestrator = RetrainingOrchestrator(improvement_threshold=0.02)
    promotion_results = retraining_orchestrator.evaluate_and_promote_all(training_results)

    logger.info("\nRetraining orchestration complete")
    logger.info(f"Results: {promotion_results}")

    return {
        "training_results": training_results,
        "promotion_results": promotion_results,
    }

# Default DAG arguments
default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "start_date": datetime(2026, 6, 1),
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# Define DAG - runs every 15 days
with DAG(
    "retraining_pipeline",
    default_args=default_args,
    description="Retrain models every 15 days with automatic promotion",
    schedule=timedelta(days=15),
    catchup=False,
    tags=["mlops", "retraining"],
) as dag:

    retrain_task = PythonOperator(
        task_id="retrain_and_promote",
        python_callable=retrain_models_task,
        pool="default_pool",
        pool_slots=1,
    )

    retrain_task
