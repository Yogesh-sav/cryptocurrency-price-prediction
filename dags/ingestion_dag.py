"""Airflow DAG for the full cryptocurrency ETL pipeline."""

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


def ingest_csv_to_mariadb(**context):
    """Load the selected 10 raw CSV files into MariaDB staging."""
    from src.ingestion.load_crypto_csvs import main

    result = main()
    if not result:
        raise RuntimeError("CSV ingestion failed")
    return result


def process_crypto_features(**context):
    """Clean staged data and create engineered ML features."""
    from src.processing.process_crypto_data import main

    result = main()
    if not result:
        raise RuntimeError("Feature processing failed")
    return result


def load_processed_warehouse(**context):
    """Load processed staging rows into the warehouse fact table."""
    from src.database.load_processed_to_mariadb import main

    result = main()
    if not result:
        raise RuntimeError("Warehouse loading failed")
    return result


def validate_warehouse(**context):
    """Validate final fact table content after ETL."""
    from src.database.load_processed_to_mariadb import verify_warehouse_load
    from src.coins import SELECTED_COIN_SYMBOLS

    report = verify_warehouse_load()
    loaded = set(report.get("coins_loaded", []))
    expected = set(SELECTED_COIN_SYMBOLS)
    missing = sorted(expected - loaded)

    if missing:
        raise RuntimeError(f"Warehouse is missing selected coins: {', '.join(missing)}")

    if report.get("quality_issues"):
        raise RuntimeError(f"Warehouse quality issues: {report['quality_issues']}")

    return report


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
    "crypto_etl_pipeline",
    default_args=default_args,
    description="Ingest selected crypto CSVs, engineer features, and load MariaDB warehouse",
    schedule="0 1 * * *",
    catchup=False,
    tags=["mlops", "etl", "mariadb"],
) as dag:
    ingest_task = PythonOperator(
        task_id="ingest_csv_to_mariadb",
        python_callable=ingest_csv_to_mariadb,
    )

    process_task = PythonOperator(
        task_id="process_crypto_features",
        python_callable=process_crypto_features,
    )

    warehouse_task = PythonOperator(
        task_id="load_processed_warehouse",
        python_callable=load_processed_warehouse,
    )

    validate_task = PythonOperator(
        task_id="validate_warehouse",
        python_callable=validate_warehouse,
    )

    ingest_task >> process_task >> warehouse_task >> validate_task
