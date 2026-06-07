"""
Airflow DAG for feature engineering and preprocessing.
Calculates engineered features (returns, MA, volatility) daily.
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models import Variable
from datetime import datetime, timedelta
import logging
import os
import sys

PROJECT_ROOT = os.getenv("PROJECT_ROOT", "/home/airflow")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(PROJECT_ROOT)

logger = logging.getLogger(__name__)

def process_crypto_data_task(**context):
    """Task to process raw crypto data and calculate engineered features."""
    from src.processing.process_crypto_data import main

    logger.info("Starting data preprocessing and feature engineering...")
    result = main()
    logger.info("Preprocessing complete.")

    return result

def calculate_feature_stats_task(**context):
    """Task to calculate and log feature statistics."""
    from src.database.connection import get_db_context
    from sqlalchemy import text

    logger.info("Calculating feature statistics...")

    try:
        with get_db_context() as session:
            # Calculate average metrics across all coins
            result = session.execute(
                text("""
                    SELECT
                        AVG(daily_return) as avg_return,
                        STD(daily_return) as std_return,
                        AVG(volatility_30) as avg_volatility,
                        COUNT(DISTINCT coin_id) as coin_count
                    FROM crypto_mlops.fact_crypto_prices f
                    JOIN crypto_mlops.dim_time t ON f.time_id = t.time_id
                    WHERE t.full_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
                """)
            ).fetchone()

            if result:
                logger.info(
                    f"Feature statistics: "
                    f"Avg Return={result[0]:.6f}, "
                    f"Std Return={result[1]:.6f}, "
                    f"Avg Volatility={result[2]:.6f}"
                )

            return {
                "avg_return": float(result[0]) if result[0] else 0,
                "std_return": float(result[1]) if result[1] else 0,
                "avg_volatility": float(result[2]) if result[2] else 0,
                "coins": int(result[3]) if result[3] else 0,
            }

    except Exception as e:
        logger.error(f"Error calculating feature stats: {e}")
        return {"status": "failed", "error": str(e)}

# Default DAG arguments
default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "start_date": datetime(2026, 5, 28),
    "email": ["mlops@crypto.local"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# Define DAG - runs daily at 02:00 UTC (after ingestion at 01:00)
with DAG(
    "preprocessing_pipeline",
    default_args=default_args,
    description="Daily cryptocurrency data preprocessing and feature engineering",
    schedule="0 2 * * *",  # Every day at 02:00 UTC
    catchup=False,
    tags=["mlops", "preprocessing", "daily"],
) as dag:

    process_task = PythonOperator(
        task_id="process_crypto_features",
        python_callable=process_crypto_data_task,
        pool="default_pool",
        pool_slots=1,
    )

    stats_task = PythonOperator(
        task_id="calculate_feature_stats",
        python_callable=calculate_feature_stats_task,
        pool="default_pool",
        pool_slots=1,
    )

    # Task dependencies
    process_task >> stats_task
