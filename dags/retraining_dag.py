"""Airflow DAG for automatic retraining every 15 days.

Pipeline:
1. Load historical selected CSV data
2. Fetch recent Coinbase API data
3. Process and engineer features
4. Load warehouse fact table
5. Retrain core ML models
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


def run_final_retraining_pipeline(**context):
    """Run ETL and retrain the final core models."""
    from src.ingestion.load_crypto_csvs import main as load_csv_main
    from src.ingestion.fetch_coinbase_api import main as coinbase_main
    from src.processing.process_crypto_data import main as processing_main
    from src.database.load_processed_to_mariadb import main as warehouse_main
    from src.training.train_core_models import main as train_core_main

    logger.info("Step 1: Loading selected CSV data")
    if not load_csv_main():
        raise RuntimeError("CSV ingestion failed")

    logger.info("Step 2: Fetching recent Coinbase API data")
    if not coinbase_main():
        raise RuntimeError("Coinbase API ingestion failed")

    logger.info("Step 3: Processing features")
    if not processing_main():
        raise RuntimeError("Feature processing failed")

    logger.info("Step 4: Loading warehouse fact table")
    if not warehouse_main():
        raise RuntimeError("Warehouse loading failed")

    logger.info("Step 5: Training core models")
    if not train_core_main():
        raise RuntimeError("Core model retraining failed")

    logger.info("Final retraining pipeline completed successfully")
    return True


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "start_date": datetime(2026, 6, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


with DAG(
    "retraining_pipeline",
    default_args=default_args,
    description="Run final ETL and core model retraining every 15 days",
    schedule="0 0 */15 * *",
    catchup=False,
    tags=["mlops", "retraining", "15-days"],
) as dag:
    retrain_task = PythonOperator(
        task_id="run_final_retraining_pipeline",
        python_callable=run_final_retraining_pipeline,
        pool="default_pool",
        pool_slots=1,
    )

    retrain_task
