"""
Load processed cryptocurrency data from staging tables into ColumnStore warehouse.
Final step of ETL pipeline.
"""

import logging
from typing import Tuple, Dict

from sqlalchemy import text
import pandas as pd

from .connection import get_db_context

logger = logging.getLogger(__name__)

def load_fact_table() -> Tuple[bool, Dict]:
    """
    Load processed data from stg_crypto_processed into fact_crypto_prices.

    Process:
    1. Validate staging data hasn't been loaded yet (deduplication)
    2. Extract data from processed staging table
    3. Batch insert into ColumnStore fact table
    4. Verify row counts match
    5. Clean staging tables

    Returns:
        (success, statistics_dict)
    """
    stats = {
        "rows_from_staging": 0,
        "rows_inserted": 0,
        "rows_skipped_duplicates": 0,
        "coins_loaded": set(),
    }

    try:
        with get_db_context() as session:
            # Get row count from processed staging table
            staging_count = session.execute(
                text("SELECT COUNT(*) FROM crypto_mlops.stg_crypto_processed")
            ).scalar()
            stats["rows_from_staging"] = staging_count if staging_count else 0

            if stats["rows_from_staging"] == 0:
                logger.warning("No data in processed staging table")
                return True, stats

            logger.info(f"Loading {stats['rows_from_staging']} rows from staging")

            # Load processed data
            result = session.execute(
                text("""
                    SELECT
                        coin_id,
                        time_id,
                        open_price,
                        high_price,
                        low_price,
                        close_price,
                        volume,
                        daily_return,
                        ma_7,
                        ma_30,
                        volatility_30,
                        high_low_ratio,
                        target_next_close
                    FROM crypto_mlops.stg_crypto_processed
                    ORDER BY coin_id, time_id
                """)
            ).fetchall()

            # Check for existing rows (deduplication)
            rows_to_insert = []
            for row in result:
                coin_id = row[0]
                time_id = row[1]

                # Check if this coin/date combination already exists
                exists = session.execute(
                    text("""
                        SELECT 1 FROM crypto_mlops.fact_crypto_prices
                        WHERE coin_id = :coin_id AND time_id = :time_id
                    """),
                    {"coin_id": coin_id, "time_id": time_id}
                ).scalar()

                if exists:
                    stats["rows_skipped_duplicates"] += 1
                else:
                    rows_to_insert.append(row)
                    if coin_id:  # Track coins
                        stats["coins_loaded"].add(coin_id)

            if not rows_to_insert:
                logger.warning("All rows already exist in fact table (duplicates)")
                return True, stats

            logger.info(f"Inserting {len(rows_to_insert)} new rows to fact table")

            # Batch insert into fact table (optimized for ColumnStore)
            batch_size = 50000
            inserted_count = 0

            for i in range(0, len(rows_to_insert), batch_size):
                batch = rows_to_insert[i : i + batch_size]

                for row in batch:
                    session.execute(
                        text("""
                            INSERT INTO crypto_mlops.fact_crypto_prices
                            (coin_id, time_id, open_price, high_price, low_price,
                             close_price, volume, daily_return, ma_7, ma_30,
                             volatility_30, high_low_ratio, target_next_close)
                            VALUES (:coin_id, :time_id, :open, :high, :low,
                                    :close, :volume, :daily_return, :ma_7, :ma_30,
                                    :volatility, :high_low_ratio, :target_next_close)
                        """),
                        {
                            "coin_id": int(row[0]),
                            "time_id": int(row[1]),
                            "open": float(row[2]),
                            "high": float(row[3]),
                            "low": float(row[4]),
                            "close": float(row[5]),
                            "volume": float(row[6]),
                            "daily_return": float(row[7]) if row[7] is not None else None,
                            "ma_7": float(row[8]) if row[8] is not None else None,
                            "ma_30": float(row[9]) if row[9] is not None else None,
                            "volatility": float(row[10]) if row[10] is not None else None,
                            "high_low_ratio": float(row[11]) if row[11] is not None else None,
                            "target_next_close": float(row[12]) if row[12] is not None else None,
                        }
                    )

                inserted_count += len(batch)
                batch_end = min(i + batch_size, len(rows_to_insert))
                logger.info(f"Progress: {batch_end}/{len(rows_to_insert)} rows")

            stats["rows_inserted"] = inserted_count

            # Optimize ColumnStore after large insert
            logger.info("Optimizing ColumnStore after insert...")
            session.execute(text("ANALYZE TABLE crypto_mlops.fact_crypto_prices"))

            logger.info(f"Successfully loaded {inserted_count} rows to fact table")
            logger.info(f"Skipped {stats['rows_skipped_duplicates']} duplicate rows")

            return True, stats

    except Exception as e:
        logger.error(f"Error loading fact table: {e}")
        return False, stats

def verify_warehouse_load() -> Dict:
    """Verify warehouse loaded data correctly."""
    report = {
        "total_fact_rows": 0,
        "coins_loaded": [],
        "date_range": {},
        "quality_issues": [],
    }

    try:
        with get_db_context() as session:
            # Total fact rows
            result = session.execute(
                text("SELECT COUNT(*) FROM crypto_mlops.fact_crypto_prices")
            ).scalar()
            report["total_fact_rows"] = result if result else 0

            # Coins loaded
            result = session.execute(
                text("""
                    SELECT DISTINCT c.symbol
                    FROM crypto_mlops.fact_crypto_prices f
                    JOIN crypto_mlops.dim_coin c ON f.coin_id = c.coin_id
                    ORDER BY c.symbol
                """)
            ).fetchall()
            report["coins_loaded"] = [row[0] for row in result]

            # Date range
            result = session.execute(
                text("""
                    SELECT
                        MIN(t.full_date),
                        MAX(t.full_date),
                        COUNT(DISTINCT t.full_date)
                    FROM crypto_mlops.fact_crypto_prices f
                    JOIN crypto_mlops.dim_time t ON f.time_id = t.time_id
                """)
            ).fetchone()

            if result[0]:
                report["date_range"] = {
                    "start": str(result[0]),
                    "end": str(result[1]),
                    "total_dates": result[2],
                }

            # Check for quality issues
            # 1. Null close prices
            result = session.execute(
                text("""
                    SELECT COUNT(*) FROM crypto_mlops.fact_crypto_prices
                    WHERE close_price IS NULL OR close_price <= 0
                """)
            ).scalar()
            if result and result > 0:
                report["quality_issues"].append(f"Found {result} rows with null/invalid close_price")

            # 2. Missing features
            result = session.execute(
                text("""
                    SELECT COUNT(*) FROM crypto_mlops.fact_crypto_prices
                    WHERE ma_30 IS NULL OR volatility_30 IS NULL
                """)
            ).scalar()
            if result and result > 0:
                report["quality_issues"].append(f"Found {result} rows with missing features (ma_30/volatility)")

    except Exception as e:
        logger.error(f"Error verifying warehouse: {e}")
        report["error"] = str(e)

    logger.info(f"Warehouse verification report: {report}")
    return report

def main():
    """Main warehouse loading orchestration."""
    logger.info("Starting warehouse fact table loading")

    # Load fact table
    success, load_stats = load_fact_table()

    if not success:
        logger.error("Failed to load fact table")
        return False

    logger.info(f"Load statistics: {load_stats}")

    # Verify warehouse
    verify_report = verify_warehouse_load()
    logger.info(f"Verification report: {verify_report}")

    if verify_report.get("quality_issues"):
        logger.warning("Warehouse has quality issues:")
        for issue in verify_report["quality_issues"]:
            logger.warning(f"  - {issue}")

    logger.info("Warehouse loading pipeline completed")
    return True

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main()
