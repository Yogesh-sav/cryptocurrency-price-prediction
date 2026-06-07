"""Airflow DAG for the final cryptocurrency ETL pipeline.

Pipeline:
1. Load selected 10 historical CSV files into MariaDB staging
2. Fetch recent Coinbase API candles into MariaDB staging
3. Process raw data and engineer ML features
4. Load processed rows into warehouse fact table
5. Validate selected coins exist in the warehouse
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


def ingest_csv_to_mariadb(**context):
    """Load the selected 10 raw CSV files into MariaDB staging."""
    from src.ingestion.load_crypto_csvs import main

    result = main()
    if not result:
        raise RuntimeError("CSV ingestion failed")
    return result


def ingest_coinbase_api_to_mariadb(**context):
    """Fetch recent Coinbase API data and append only new rows."""
    from src.ingestion.fetch_coinbase_api import main

    result = main()
    if not result:
        raise RuntimeError("Coinbase API ingestion failed")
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

    # Some feature nulls are expected at time-series boundaries.
    # Example: first daily_return and last target_next_close per coin.
    if report.get("quality_issues"):
        logger.warning("Warehouse quality warnings: %s", report["quality_issues"])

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
    description="CSV + Coinbase ingestion, feature engineering, and MariaDB warehouse load",
    schedule="0 1 * * *",
    catchup=False,
    tags=["mlops", "etl", "mariadb", "coinbase"],
) as dag:
    ingest_csv_task = PythonOperator(
        task_id="ingest_csv_to_mariadb",
        python_callable=ingest_csv_to_mariadb,
    )

    ingest_api_task = PythonOperator(
        task_id="ingest_coinbase_api_to_mariadb",
        python_callable=ingest_coinbase_api_to_mariadb,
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

    ingest_csv_task >> ingest_api_task >> process_task >> warehouse_task >> validate_task
