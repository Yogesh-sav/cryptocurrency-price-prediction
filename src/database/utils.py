"""
Database utility functions for schema management and data loading.
Optimized for MariaDB ColumnStore analytical workloads.
"""

import logging
import os
from pathlib import Path
from sqlalchemy import text
from .connection import get_db_context, get_engine, check_connection

logger = logging.getLogger(__name__)

SQL_DIR = Path(__file__).parent.parent.parent / "sql"

def execute_sql_file(filename: str) -> bool:
    """
    Execute SQL script file.

    Args:
        filename: SQL file name in sql/schema or sql/migrations

    Returns:
        True if successful, False otherwise
    """
    file_path = None

    # Check in schema directory
    schema_file = SQL_DIR / "schema" / filename
    if schema_file.exists():
        file_path = schema_file

    # Check in migrations directory
    migrations_file = SQL_DIR / "migrations" / filename
    if migrations_file.exists():
        file_path = migrations_file

    if not file_path:
        logger.error(f"SQL file not found: {filename}")
        return False

    try:
        with open(file_path, "r") as f:
            sql_script = f.read()

        with get_db_context() as session:
            # Split by semicolon and execute each statement
            statements = [s.strip() for s in sql_script.split(";") if s.strip()]
            for statement in statements:
                session.execute(text(statement))
                logger.debug(f"Executed: {statement[:100]}...")

        logger.info(f"Successfully executed: {filename}")
        return True

    except Exception as e:
        logger.error(f"Error executing {filename}: {e}")
        return False

def initialize_warehouse():
    """
    Initialize the complete warehouse schema.
    Runs all schema setup scripts in order.
    """
    if not check_connection():
        logger.error("Cannot initialize warehouse: no database connection")
        return False

    logger.info("Initializing crypto_mlops warehouse...")

    # Execute schema creation (creates database, tables, views)
    if not execute_sql_file("01_create_warehouse.sql"):
        logger.error("Failed to create warehouse schema")
        return False

    # Execute indexes creation
    if not execute_sql_file("02_create_indexes.sql"):
        logger.warning("Failed to create indexes (non-critical)")

    logger.info("Warehouse initialization complete")
    return True

def get_columnstore_stats():
    """Get ColumnStore compression and performance statistics."""
    try:
        with get_db_context() as session:
            result = session.execute(text("""
                SELECT
                    TABLE_NAME,
                    COUNT(*) as segment_count,
                    SUM(SEGMENT_SIZE) / (1024*1024) as size_mb,
                    ROUND(
                        SUM(SEGMENT_SIZE) / SUM(UNCOMPRESSED_SIZE) * 100, 2
                    ) as compression_ratio_pct
                FROM INFORMATION_SCHEMA.COLUMNSTORE_SEGMENTS
                WHERE TABLE_SCHEMA = 'crypto_mlops'
                GROUP BY TABLE_NAME
            """)).fetchall()

            stats = {}
            for row in result:
                stats[row[0]] = {
                    "segments": row[1],
                    "size_mb": float(row[2]) if row[2] else 0,
                    "compression_ratio_pct": float(row[3]) if row[3] else 0,
                }
            return stats

    except Exception as e:
        logger.warning(f"Could not get ColumnStore stats: {e}")
        return {}

def get_table_row_count(table_name: str) -> int:
    """Get row count for a specific table."""
    try:
        with get_db_context() as session:
            result = session.execute(
                text(f"SELECT COUNT(*) FROM crypto_mlops.{table_name}")
            ).scalar()
            return result if result else 0
    except Exception as e:
        logger.error(f"Error getting row count for {table_name}: {e}")
        return -1

def get_database_size_mb() -> float:
    """Get total database size in MB."""
    try:
        with get_db_context() as session:
            result = session.execute(text("""
                SELECT
                    SUM(DATA_LENGTH + INDEX_LENGTH) / (1024*1024) as size_mb
                FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_SCHEMA = 'crypto_mlops'
            """)).scalar()
            return float(result) if result else 0.0
    except Exception as e:
        logger.error(f"Error getting database size: {e}")
        return -1.0

def truncate_staging_tables():
    """Clear staging tables (stg_crypto_raw, stg_crypto_processed)."""
    try:
        with get_db_context() as session:
            session.execute(text("TRUNCATE TABLE crypto_mlops.stg_crypto_raw"))
            session.execute(text("TRUNCATE TABLE crypto_mlops.stg_crypto_processed"))
            logger.info("Staging tables truncated")
            return True
    except Exception as e:
        logger.error(f"Error truncating staging tables: {e}")
        return False

def analyze_tables():
    """Run ANALYZE on all ColumnStore tables for optimization."""
    tables = ["fact_crypto_prices", "mart_daily_coin_stats"]
    try:
        with get_db_context() as session:
            for table in tables:
                session.execute(text(f"ANALYZE TABLE crypto_mlops.{table}"))
                logger.info(f"Analyzed table: {table}")
        return True
    except Exception as e:
        logger.error(f"Error analyzing tables: {e}")
        return False

def get_coin_id(symbol: str) -> int:
    """Get coin_id for a cryptocurrency symbol."""
    try:
        with get_db_context() as session:
            result = session.execute(
                text("SELECT coin_id FROM crypto_mlops.dim_coin WHERE symbol = :symbol"),
                {"symbol": symbol}
            ).scalar()
            return result if result else None
    except Exception as e:
        logger.error(f"Error getting coin_id for {symbol}: {e}")
        return None

def get_time_id(date_str: str) -> int:
    """Get time_id for a specific date (YYYY-MM-DD format)."""
    try:
        with get_db_context() as session:
            result = session.execute(
                text("SELECT time_id FROM crypto_mlops.dim_time WHERE full_date = :date"),
                {"date": date_str}
            ).scalar()
            return result if result else None
    except Exception as e:
        logger.error(f"Error getting time_id for {date_str}: {e}")
        return None

def get_last_data_date() -> str:
    """Get the most recent date in the fact table (YYYY-MM-DD)."""
    try:
        with get_db_context() as session:
            result = session.execute(text("""
                SELECT MAX(t.full_date)
                FROM crypto_mlops.fact_crypto_prices f
                JOIN crypto_mlops.dim_time t ON f.time_id = t.time_id
            """)).scalar()
            return str(result) if result else None
    except Exception as e:
        logger.error(f"Error getting last data date: {e}")
        return None

def backup_fact_table(backup_suffix: str = "backup") -> bool:
    """
    Create a backup of fact_crypto_prices table.
    WARNING: Creates a duplicate table with all data.
    """
    backup_table = f"fact_crypto_prices_{backup_suffix}"
    try:
        with get_db_context() as session:
            session.execute(text(f"""
                CREATE TABLE crypto_mlops.{backup_table}
                LIKE crypto_mlops.fact_crypto_prices
            """))
            session.execute(text(f"""
                INSERT INTO crypto_mlops.{backup_table}
                SELECT * FROM crypto_mlops.fact_crypto_prices
            """))
            logger.info(f"Backup created: {backup_table}")
            return True
    except Exception as e:
        logger.error(f"Error creating backup: {e}")
        return False
