"""
Data quality monitoring and drift detection for cryptocurrency price data.
Tracks data completeness, freshness, outliers, and anomalies.
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

from sqlalchemy import text
from src.database.connection import get_db_context

logger = logging.getLogger(__name__)


def check_data_completeness() -> Dict[str, float]:
    """
    Calculate data completeness score (0-100%).
    Checks for NULL values in critical columns.

    Returns:
        Dict with completeness percentage, total records, and valid records
    """
    try:
        with get_db_context() as session:
            # Get total count
            total_result = session.execute(
                text("SELECT COUNT(*) as count FROM crypto_mlops.fact_crypto_prices")
            ).fetchone()
            total = total_result[0] if total_result else 0

            # Get valid (non-null) count
            valid_result = session.execute(
                text("""
                    SELECT COUNT(*) as count
                    FROM crypto_mlops.fact_crypto_prices
                    WHERE close_price IS NOT NULL
                    AND volume IS NOT NULL
                    AND time_id IS NOT NULL
                """)
            ).fetchone()
            valid = valid_result[0] if valid_result else 0

            completeness = (valid / total * 100) if total > 0 else 0

            logger.info(
                f"Data completeness: {completeness:.2f}% "
                f"({valid}/{total} records valid)"
            )

            return {
                "completeness_percent": completeness,
                "total_records": total,
                "valid_records": valid,
            }

    except Exception as e:
        logger.error(f"Error checking data completeness: {e}")
        return {"completeness_percent": 0, "total_records": 0, "valid_records": 0}


def check_data_freshness() -> Dict[str, float]:
    """
    Check how old the most recent data point is.

    Returns:
        Dict with hours since last data point and date of last record
    """
    try:
        with get_db_context() as session:
            result = session.execute(
                text("""
                    SELECT MAX(t.full_date) as latest_date
                    FROM crypto_mlops.fact_crypto_prices f
                    JOIN crypto_mlops.dim_time t ON f.time_id = t.time_id
                """)
            ).fetchone()

            if result and result[0]:
                latest_date = result[0]
                now = datetime.utcnow()

                if isinstance(latest_date, str):
                    latest_date = datetime.fromisoformat(latest_date)

                hours_old = (now - latest_date).total_seconds() / 3600

                logger.info(f"Data freshness: {hours_old:.1f} hours old (last: {latest_date})")

                return {
                    "hours_old": hours_old,
                    "last_update": latest_date.isoformat(),
                }

            return {"hours_old": -1, "last_update": None}

    except Exception as e:
        logger.error(f"Error checking data freshness: {e}")
        return {"hours_old": -1, "last_update": None}


def detect_outliers() -> Dict[str, float]:
    """
    Detect price outliers (>3 standard deviations from mean).

    Returns:
        Dict with outlier count, statistics, and percentage
    """
    try:
        with get_db_context() as session:
            # Get statistics
            stats_result = session.execute(
                text("""
                    SELECT
                        COUNT(*) as total_count,
                        AVG(close_price) as avg_price,
                        STDDEV(close_price) as std_price,
                        MIN(close_price) as min_price,
                        MAX(close_price) as max_price
                    FROM crypto_mlops.fact_crypto_prices
                    WHERE close_price > 0
                """)
            ).fetchone()

            if not stats_result:
                return {
                    "outlier_count": 0,
                    "outlier_percent": 0,
                    "avg_price": 0,
                    "std_dev": 0,
                }

            total, avg_price, std_price, min_price, max_price = stats_result

            # Detect outliers (±3 sigma)
            if std_price and std_price > 0:
                lower_bound = avg_price - (3 * std_price)
                upper_bound = avg_price + (3 * std_price)

                outlier_result = session.execute(
                    text("""
                        SELECT COUNT(*) as outlier_count
                        FROM crypto_mlops.fact_crypto_prices
                        WHERE close_price < :lower_bound OR close_price > :upper_bound
                    """),
                    {"lower_bound": lower_bound, "upper_bound": upper_bound},
                ).fetchone()

                outlier_count = outlier_result[0] if outlier_result else 0
            else:
                outlier_count = 0

            outlier_percent = (outlier_count / total * 100) if total > 0 else 0

            logger.info(
                f"Outlier detection: {outlier_count} outliers ({outlier_percent:.2f}%) "
                f"Mean: ${avg_price:.2f}, StdDev: ${std_price:.2f}"
            )

            return {
                "outlier_count": outlier_count,
                "outlier_percent": outlier_percent,
                "total_records": total,
                "avg_price": float(avg_price) if avg_price else 0,
                "std_dev": float(std_price) if std_price else 0,
                "min_price": float(min_price) if min_price else 0,
                "max_price": float(max_price) if max_price else 0,
            }

    except Exception as e:
        logger.error(f"Error detecting outliers: {e}")
        return {
            "outlier_count": 0,
            "outlier_percent": 0,
            "avg_price": 0,
            "std_dev": 0,
        }


def check_data_staleness_by_coin() -> Dict[str, Dict]:
    """
    Check data staleness for each coin separately.

    Returns:
        Dict mapping coin symbols to staleness info
    """
    try:
        with get_db_context() as session:
            result = session.execute(
                text("""
                    SELECT
                        c.symbol,
                        MAX(t.full_date) as latest_date,
                        COUNT(*) as record_count
                    FROM crypto_mlops.fact_crypto_prices f
                    JOIN crypto_mlops.dim_time t ON f.time_id = t.time_id
                    JOIN crypto_mlops.dim_coin c ON f.coin_id = c.coin_id
                    GROUP BY c.symbol, c.coin_id
                    ORDER BY c.symbol
                """)
            ).fetchall()

            staleness_map = {}
            now = datetime.utcnow()

            for symbol, latest_date, record_count in result:
                if isinstance(latest_date, str):
                    latest_date = datetime.fromisoformat(latest_date)

                hours_old = (now - latest_date).total_seconds() / 3600
                staleness_map[symbol] = {
                    "hours_old": hours_old,
                    "last_update": latest_date.isoformat(),
                    "record_count": record_count,
                    "stale": hours_old > 24,
                }

            return staleness_map

    except Exception as e:
        logger.error(f"Error checking coin staleness: {e}")
        return {}
