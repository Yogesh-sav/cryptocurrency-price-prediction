"""Airflow DAG for core cryptocurrency ML model training.

This DAG trains only the final production-ready tabular models:
1. Linear Regression
2. Random Forest
3. XGBoost

It does not run ARIMA or LSTM because those are optional experimental models.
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


def train_core_models_task(**context):
    """Train Linear Regression, Random Forest, and XGBoost for the selected 10 coins."""
    from src.training.train_core_models import main

    logger.info("Starting core model training...")
    result = main()

    if not result:
        raise RuntimeError("Core model training failed")

    logger.info("Core model training completed successfully")
    return result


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
    "training_pipeline",
    default_args=default_args,
    description="Train Linear Regression, Random Forest, and XGBoost models",
    schedule=None,
    catchup=False,
    tags=["mlops", "training", "core-models"],
) as dag:
    train_task = PythonOperator(
        task_id="train_core_models",
        python_callable=train_core_models_task,
        pool="default_pool",
        pool_slots=1,
    )

    train_task
