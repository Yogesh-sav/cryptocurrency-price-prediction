"""
Cryptocurrency CSV ingestion pipeline.
Loads CSV files from data/raw/ and validates before staging.
"""

import logging
import os
import glob
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict

import pandas as pd
from sqlalchemy import text

from src.database.connection import get_db_context
from src.coins import SELECTED_COIN_SYMBOLS

logger = logging.getLogger(__name__)

RAW_DATA_PATH = "data/raw/*.csv"
STAGING_OUTPUT_PATH = "data/staging/staging_crypto_data.csv"

# Expected columns in cryptocurrency CSV files
REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]

def validate_csv_structure(df: pd.DataFrame, filename: str) -> Tuple[bool, List[str]]:
    """
    Validate CSV has required columns and correct data types.

    Returns:
        (is_valid, error_messages)
    """
    errors = []

    # Check required columns exist
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")

    # Check no completely empty rows
    if df.isnull().all(axis=1).any():
        empty_count = df.isnull().all(axis=1).sum()
        errors.append(f"Found {empty_count} completely empty rows")

    # Check numeric columns are numeric
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        if col in df.columns:
            try:
                pd.to_numeric(df[col], errors="coerce")
            except Exception as e:
                errors.append(f"Column {col} cannot be converted to numeric: {e}")

    # Check Date column is valid date format
    if "Date" in df.columns:
        try:
            pd.to_datetime(df["Date"], errors="coerce")
        except Exception as e:
            errors.append(f"Date column has invalid format: {e}")

    return len(errors) == 0, errors

def load_csv_files(data_path: str = RAW_DATA_PATH) -> Tuple[pd.DataFrame, Dict]:
    """
    Load and combine only the approved cryptocurrency CSV files.

    Args:
        data_path: Glob pattern for CSV files

    Returns:
        (combined_dataframe, metadata_dict)
    """
    selected_symbols = set(SELECTED_COIN_SYMBOLS)
    csv_files = sorted(glob.glob(data_path))

    if not csv_files:
        logger.warning(f"No CSV files found at: {data_path}")
        return pd.DataFrame(), {}

    logger.info(f"Found {len(csv_files)} CSV files")

    all_dataframes = []
    metadata = {
        "files_loaded": 0,
        "files_skipped": 0,
        "total_rows_loaded": 0,
        "coins": [],
        "allowed_coins": SELECTED_COIN_SYMBOLS,
    }

    for file_path in csv_files:
        try:
            # Extract coin symbol from filename (e.g., "BTC.csv" -> "BTC")
            filename = os.path.basename(file_path)
            coin_symbol = filename.replace(".csv", "").upper()

            if coin_symbol not in selected_symbols:
                logger.info(f"Skipping {filename}: not in selected 10-coin allowlist")
                metadata["files_skipped"] += 1
                continue

            # Load CSV
            df = pd.read_csv(file_path)

            # Validate structure
            is_valid, errors = validate_csv_structure(df, filename)

            if not is_valid:
                logger.error(f"Validation failed for {filename}:")
                for error in errors:
                    logger.error(f"  - {error}")
                metadata["files_skipped"] += 1
                continue

            # Add coin symbol column
            df["symbol"] = coin_symbol

            # Standardize column names to lowercase with underscores
            df.columns = [col.lower().replace(" ", "_") for col in df.columns]

            logger.info(f"Loaded {coin_symbol}: {len(df)} rows")

            all_dataframes.append(df)
            metadata["files_loaded"] += 1
            metadata["total_rows_loaded"] += len(df)
            metadata["coins"].append(coin_symbol)

        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            metadata["files_skipped"] += 1
            continue

    if not all_dataframes:
        logger.error("No valid CSV files to combine")
        return pd.DataFrame(), metadata

    missing_symbols = selected_symbols - set(metadata["coins"])
    if missing_symbols:
        logger.warning(
            "Missing selected CSV files: %s",
            ", ".join(sorted(missing_symbols)),
        )

    # Combine all dataframes
    combined_df = pd.concat(all_dataframes, ignore_index=True)

    logger.info(f"Combined data shape: {combined_df.shape}")
    logger.info(f"Coins loaded: {', '.join(sorted(metadata['coins']))}")

    return combined_df, metadata

def load_to_staging_table(df: pd.DataFrame) -> bool:
    """
    Load dataframe into stg_crypto_raw staging table.

    Args:
        df: DataFrame with columns: date, symbol, open, high, low, close, volume

    Returns:
        True if successful, False otherwise
    """
    if df.empty:
        logger.error("Cannot load empty dataframe to staging table")
        return False

    try:
        with get_db_context() as session:
            # Clear staging table first
            session.execute(text("TRUNCATE TABLE crypto_mlops.stg_crypto_raw"))
            logger.info("Staging table cleared")

            # Prepare data for insert
            # Insert in batches of 10000 for ColumnStore optimization
            batch_size = 10000
            total_rows = len(df)

            for i in range(0, total_rows, batch_size):
                batch = df.iloc[i : i + batch_size]

                # Build INSERT statement
                for _, row in batch.iterrows():
                    session.execute(
                        text("""
                            INSERT INTO crypto_mlops.stg_crypto_raw
                            (symbol, date_str, open_price, high_price, low_price,
                             close_price, volume)
                            VALUES (:symbol, :date_str, :open, :high, :low,
                                    :close, :volume)
                        """),
                        {
                            "symbol": row["symbol"],
                            "date_str": str(row["date"]),
                            "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "volume": float(row["volume"]),
                        }
                    )

                batch_end = min(i + batch_size, total_rows)
                logger.info(f"Loaded {batch_end}/{total_rows} rows to staging")

        logger.info(f"Successfully loaded {total_rows} rows to staging table")
        return True

    except Exception as e:
        logger.error(f"Error loading to staging table: {e}")
        return False

def validate_staging_data() -> Tuple[bool, Dict]:
    """
    Validate data quality in staging table.

    Returns:
        (is_valid, validation_report)
    """
    report = {
        "total_rows": 0,
        "null_dates": 0,
        "null_prices": 0,
        "zero_volumes": 0,
        "invalid_prices": 0,
        "coins": set(),
    }

    try:
        with get_db_context() as session:
            # Get row count
            result = session.execute(
                text("SELECT COUNT(*) FROM crypto_mlops.stg_crypto_raw")
            ).scalar()
            report["total_rows"] = result if result else 0

            # Check for null dates
            result = session.execute(
                text("""
                    SELECT COUNT(*) FROM crypto_mlops.stg_crypto_raw
                    WHERE date_str IS NULL OR date_str = ''
                """)
            ).scalar()
            report["null_dates"] = result if result else 0

            # Check for null prices
            result = session.execute(
                text("""
                    SELECT COUNT(*) FROM crypto_mlops.stg_crypto_raw
                    WHERE close_price IS NULL OR close_price <= 0
                """)
            ).scalar()
            report["null_prices"] = result if result else 0

            # Check for zero volumes
            result = session.execute(
                text("""
                    SELECT COUNT(*) FROM crypto_mlops.stg_crypto_raw
                    WHERE volume = 0 OR volume IS NULL
                """)
            ).scalar()
            report["zero_volumes"] = result if result else 0

            # Check price logic (high >= low, etc)
            result = session.execute(
                text("""
                    SELECT COUNT(*) FROM crypto_mlops.stg_crypto_raw
                    WHERE high_price < low_price
                       OR close_price > high_price
                       OR close_price < low_price
                """)
            ).scalar()
            report["invalid_prices"] = result if result else 0

            # Get unique coins
            result = session.execute(
                text("SELECT DISTINCT symbol FROM crypto_mlops.stg_crypto_raw")
            ).fetchall()
            report["coins"] = {row[0] for row in result}

        # Determine if data is valid
        is_valid = (
            report["null_dates"] == 0
            and report["null_prices"] == 0
            and report["invalid_prices"] == 0
        )

        logger.info(f"Staging validation complete: {report}")
        return is_valid, report

    except Exception as e:
        logger.error(f"Error validating staging data: {e}")
        return False, report

def save_staging_to_csv(df: pd.DataFrame, output_path: str = STAGING_OUTPUT_PATH) -> bool:
    """Save staging dataframe to CSV for inspection."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Saved staging file: {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving staging CSV: {e}")
        return False

def main():
    """Main ingestion pipeline orchestration."""
    logger.info("Starting cryptocurrency data ingestion pipeline")

    # Load CSV files
    df, metadata = load_csv_files()

    if df.empty:
        logger.error("Ingestion failed: no data loaded")
        return False

    logger.info(f"Metadata: {metadata}")

    # Save staging CSV for inspection
    save_staging_to_csv(df)

    # Load to staging table
    if not load_to_staging_table(df):
        logger.error("Failed to load data to staging table")
        return False

    # Validate staging data
    is_valid, validation_report = validate_staging_data()

    if not is_valid:
        logger.error(f"Data validation failed: {validation_report}")
        return False

    logger.info("Ingestion pipeline completed successfully")
    return True

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main()
