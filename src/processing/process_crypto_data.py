"""
Feature engineering and data processing pipeline.
Transforms raw cryptocurrency data into ML-ready features.
"""

import logging
from typing import Tuple, Optional, Dict
from datetime import datetime

import pandas as pd
import numpy as np
from sqlalchemy import bindparam, text

from src.database.connection import get_db_context
from src.coins import SELECTED_COIN_SYMBOLS

logger = logging.getLogger(__name__)

# Feature engineering configuration
MA_SHORT_WINDOW = 7      # Short-term moving average
MA_LONG_WINDOW = 30      # Long-term moving average
VOLATILITY_WINDOW = 30   # Rolling volatility window

def load_raw_data_from_staging() -> pd.DataFrame:
    """Load raw cryptocurrency data from staging table."""
    try:
        with get_db_context() as session:
            result = session.execute(
                text("""
                    SELECT
                        symbol,
                        date_str as date,
                        open_price as open,
                        high_price as high,
                        low_price as low,
                        close_price as close,
                        volume
                    FROM crypto_mlops.stg_crypto_raw
                    WHERE symbol IN :symbols
                    ORDER BY symbol, date_str
                """)
                .bindparams(bindparam("symbols", expanding=True)),
                {"symbols": SELECTED_COIN_SYMBOLS},
            ).fetchall()

            df = pd.DataFrame(result, columns=[
                "symbol", "date", "open", "high", "low", "close", "volume"
            ])

            logger.info(f"Loaded {len(df)} rows from staging")
            return df

    except Exception as e:
        logger.error(f"Error loading raw data from staging: {e}")
        return pd.DataFrame()

def validate_and_clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and clean raw data.

    Operations:
    - Convert date to datetime
    - Convert numeric columns to float
    - Remove invalid rows
    - Handle missing values
    """
    if df.empty:
        logger.warning("Cannot clean empty dataframe")
        return df

    original_count = len(df)

    # Convert date to datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # Convert numeric columns
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows with missing numeric data
    df = df.dropna(subset=numeric_cols)

    # Remove rows where prices are invalid
    df = df[
        (df["close"] > 0) &
        (df["high"] >= df["low"]) &
        (df["high"] >= df["close"]) &
        (df["low"] <= df["close"]) &
        (df["volume"] >= 0)
    ]

    dropped_count = original_count - len(df)
    logger.info(f"Cleaned data: dropped {dropped_count} invalid rows")

    # Sort by symbol and date for feature engineering
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer time-series features for ML models.

    Features:
    - daily_return: day-over-day percentage change in close
    - ma_7: 7-day moving average of close
    - ma_30: 30-day moving average of close
    - volatility_30: 30-day rolling volatility (std dev)
    - high_low_ratio: (high - low) / close (intraday volatility)
    - target_next_close: next day's close price for supervised forecasting
    """
    if df.empty:
        logger.warning("Cannot engineer features on empty dataframe")
        return df

    logger.info("Engineering features...")

    # Daily return: (close - open) / open
    df["daily_return"] = df.groupby("symbol")["close"].pct_change()

    # Moving averages (per coin)
    df["ma_7"] = df.groupby("symbol")["close"].transform(
        lambda x: x.rolling(window=MA_SHORT_WINDOW, min_periods=1).mean()
    )
    df["ma_30"] = df.groupby("symbol")["close"].transform(
        lambda x: x.rolling(window=MA_LONG_WINDOW, min_periods=1).mean()
    )

    # Volatility (rolling standard deviation)
    df["volatility_30"] = df.groupby("symbol")["close"].transform(
        lambda x: x.rolling(window=VOLATILITY_WINDOW, min_periods=1).std()
    )

    # Intraday volatility
    df["high_low_ratio"] = (df["high"] - df["low"]) / df["close"]

    # Supervised target: next available close for the same coin.
    df["target_next_close"] = df.groupby("symbol")["close"].shift(-1)

    logger.info(f"Engineered {len(df)} feature rows")

    return df

def validate_features(df: pd.DataFrame) -> Tuple[bool, Dict]:
    """
    Validate engineered features for quality issues.

    Returns:
        (is_valid, validation_report)
    """
    report = {
        "total_rows": len(df),
        "nan_daily_return": 0,
        "nan_ma_7": 0,
        "nan_ma_30": 0,
        "nan_volatility": 0,
        "nan_high_low_ratio": 0,
        "nan_target_next_close": 0,
        "invalid_values": 0,
    }

    # Count NaNs
    report["nan_daily_return"] = df["daily_return"].isna().sum()
    report["nan_ma_7"] = df["ma_7"].isna().sum()
    report["nan_ma_30"] = df["ma_30"].isna().sum()
    report["nan_volatility"] = df["volatility_30"].isna().sum()
    report["nan_high_low_ratio"] = df["high_low_ratio"].isna().sum()
    report["nan_target_next_close"] = df["target_next_close"].isna().sum()

    # Check for inf values
    report["invalid_values"] = (
        np.isinf(df["daily_return"]).sum() +
        np.isinf(df["ma_7"]).sum() +
        np.isinf(df["ma_30"]).sum() +
        np.isinf(df["volatility_30"]).sum() +
        np.isinf(df["target_next_close"].dropna()).sum()
    )

    expected_target_nulls = df["symbol"].nunique()

    # Allow rolling-feature NaNs at the start and one target NaN at the end of each coin.
    is_valid = (
        report["invalid_values"] == 0 and
        report["nan_ma_30"] < len(df) * 0.1 and
        report["nan_target_next_close"] <= expected_target_nulls
    )

    logger.info(f"Feature validation: {report}")
    return is_valid, report

def load_processed_to_staging_table(df: pd.DataFrame) -> bool:
    """
    Load processed features to stg_crypto_processed staging table.

    Steps:
    1. Map symbol to coin_id
    2. Map date to time_id
    3. Verify all mapped correctly
    4. Bulk insert to staging table
    """
    if df.empty:
        logger.error("Cannot load empty dataframe")
        return False

    try:
        with get_db_context() as session:
            # Clear staging table
            session.execute(text("TRUNCATE TABLE crypto_mlops.stg_crypto_processed"))

            # Get coin_id mapping
            coin_results = session.execute(
                text("SELECT symbol, coin_id FROM crypto_mlops.dim_coin")
            ).fetchall()
            coin_map = {symbol: coin_id for symbol, coin_id in coin_results}

            # Get time_id mapping
            time_results = session.execute(
                text("""
                    SELECT DATE_FORMAT(full_date, '%Y-%m-%d'), time_id
                    FROM crypto_mlops.dim_time
                """)
            ).fetchall()
            time_map = {date_str: time_id for date_str, time_id in time_results}

            # Map IDs
            df["coin_id"] = df["symbol"].map(coin_map)
            df["time_id"] = df["date"].dt.strftime("%Y-%m-%d").map(time_map)

            # Check for unmapped values
            unmapped_coins = df[df["coin_id"].isna()]["symbol"].nunique()
            unmapped_dates = df[df["time_id"].isna()]["date"].nunique()

            if unmapped_coins > 0 or unmapped_dates > 0:
                logger.error(f"Unmapped coins: {unmapped_coins}, Unmapped dates: {unmapped_dates}")
                return False

            # Remove rows with NaN IDs
            df = df.dropna(subset=["coin_id", "time_id"])

            # Insert to staging table in batches
            batch_size = 5000
            for i in range(0, len(df), batch_size):
                batch = df.iloc[i : i + batch_size]

                for _, row in batch.iterrows():
                    session.execute(
                        text("""
                            INSERT INTO crypto_mlops.stg_crypto_processed
                            (coin_id, time_id, open_price, high_price, low_price,
                             close_price, volume, daily_return, ma_7, ma_30,
                             volatility_30, high_low_ratio, target_next_close)
                            VALUES (:coin_id, :time_id, :open, :high, :low,
                                    :close, :volume, :daily_return, :ma_7, :ma_30,
                                    :volatility, :high_low_ratio, :target_next_close)
                        """),
                        {
                            "coin_id": int(row["coin_id"]),
                            "time_id": int(row["time_id"]),
                            "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "volume": float(row["volume"]),
                            "daily_return": float(row["daily_return"]) if pd.notna(row["daily_return"]) else None,
                            "ma_7": float(row["ma_7"]) if pd.notna(row["ma_7"]) else None,
                            "ma_30": float(row["ma_30"]) if pd.notna(row["ma_30"]) else None,
                            "volatility": float(row["volatility_30"]) if pd.notna(row["volatility_30"]) else None,
                            "high_low_ratio": float(row["high_low_ratio"]) if pd.notna(row["high_low_ratio"]) else None,
                            "target_next_close": float(row["target_next_close"]) if pd.notna(row["target_next_close"]) else None,
                        }
                    )

                batch_end = min(i + batch_size, len(df))
                logger.info(f"Loaded {batch_end}/{len(df)} rows to processed staging")

        logger.info(f"Successfully loaded {len(df)} processed rows to staging")
        return True

    except Exception as e:
        logger.error(f"Error loading to staging table: {e}")
        return False

def main():
    """Main feature engineering pipeline."""
    logger.info("Starting feature engineering pipeline")

    # Load raw data
    df = load_raw_data_from_staging()
    if df.empty:
        logger.error("Pipeline failed: no data loaded")
        return False

    logger.info(f"Initial data shape: {df.shape}")

    # Clean data
    df = validate_and_clean_data(df)
    logger.info(f"After cleaning: {df.shape}")

    # Engineer features
    df = engineer_features(df)
    logger.info(f"After feature engineering: {df.shape}")

    # Validate features
    is_valid, validation_report = validate_features(df)
    if not is_valid:
        logger.error(f"Feature validation failed: {validation_report}")
        return False

    # Load to staging table
    if not load_processed_to_staging_table(df):
        logger.error("Failed to load processed data to staging table")
        return False

    logger.info("Feature engineering pipeline completed successfully")
    return True

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main()
