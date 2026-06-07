#!/usr/bin/env python3
"""
Integration test for Phase 5 ETL pipeline.
Tests ingestion and processing logic without requiring Docker.
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.load_crypto_csvs import load_csv_files, validate_csv_structure
from src.processing.process_crypto_data import (
    validate_and_clean_data,
    engineer_features,
    validate_features,
)
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def test_csv_loading():
    """Test CSV loading and validation."""
    logger.info("=" * 60)
    logger.info("TEST 1: CSV Loading & Validation")
    logger.info("=" * 60)

    df, metadata = load_csv_files("data/raw/*.csv")

    assert not df.empty, "DataFrame is empty"
    assert len(df) > 0, "No rows loaded"

    logger.info(f"✓ Loaded {len(df)} rows from {metadata['files_loaded']} CSV files")
    logger.info(f"✓ Coins: {', '.join(sorted(metadata['coins']))}")
    logger.info(f"✓ Skipped: {metadata['files_skipped']} files")

    # Validate sample
    assert "symbol" in df.columns
    assert "date" in df.columns
    assert "open" in df.columns
    assert "close" in df.columns
    assert "volume" in df.columns

    logger.info("✓ All required columns present")
    logger.info(f"✓ Data shape: {df.shape}")

    # Convert date for display
    try:
        date_sorted = pd.to_datetime(df['date']).sort_values()
        logger.info(f"✓ Date range: {date_sorted.iloc[0].date()} to {date_sorted.iloc[-1].date()}")
    except:
        logger.info(f"✓ Date range: {sorted(df['date'].unique())[0]} to {sorted(df['date'].unique())[-1]}")

    return df

def test_data_cleaning(df):
    """Test data cleaning and validation."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 2: Data Cleaning & Validation")
    logger.info("=" * 60)

    original_len = len(df)
    df_clean = validate_and_clean_data(df)

    logger.info(f"✓ Original rows: {original_len}")
    logger.info(f"✓ After cleaning: {len(df_clean)}")
    logger.info(f"✓ Rows removed: {original_len - len(df_clean)}")

    # Verify no NaNs in critical columns
    assert df_clean["date"].notna().all(), "Found null dates"
    assert df_clean["close"].notna().all(), "Found null close prices"
    assert (df_clean["close"] > 0).all(), "Found zero/negative prices"

    logger.info("✓ No null values in critical columns")
    logger.info("✓ All prices are positive")

    return df_clean

def test_feature_engineering(df):
    """Test feature engineering."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 3: Feature Engineering")
    logger.info("=" * 60)

    df_features = engineer_features(df)

    logger.info(f"✓ Engineered {len(df_features)} rows")

    # Check features exist
    feature_cols = ["daily_return", "ma_7", "ma_30", "volatility_30", "high_low_ratio"]
    for col in feature_cols:
        assert col in df_features.columns, f"Missing feature: {col}"

    logger.info(f"✓ All features present: {', '.join(feature_cols)}")

    # Validate features
    is_valid, report = validate_features(df_features)
    logger.info(f"✓ Validation report:")
    for key, value in report.items():
        logger.info(f"  - {key}: {value}")

    assert is_valid, "Feature validation failed"
    logger.info("✓ Feature validation passed")

    return df_features

def test_data_statistics(df):
    """Display data statistics."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 4: Data Statistics")
    logger.info("=" * 60)

    # Stats by coin
    coin_stats = df.groupby("symbol").agg({
        "date": "count",
        "close": ["min", "max", "mean"],
        "volume": "mean",
    }).round(2)

    logger.info("\nPrice & Volume Statistics (by coin):")
    logger.info(coin_stats)

    # Stats for each coin
    logger.info("\nDetailed Statistics (per coin):")
    for coin in sorted(df["symbol"].unique()):
        coin_df = df[df["symbol"] == coin]
        close_prices = coin_df["close"]
        logger.info(
            f"  {coin}: {len(coin_df)} rows | "
            f"Price: ${close_prices.min():.2f}-${close_prices.max():.2f} | "
            f"Avg: ${close_prices.mean():.2f}"
        )

    # Daily return statistics
    if "daily_return" in df.columns:
        logger.info("\nDaily Return Statistics:")
        daily_return_stats = df.groupby("symbol")["daily_return"].agg([
            "min", "max", "mean", "std"
        ]).round(6)
        logger.info(daily_return_stats)

def main():
    """Run all tests."""
    try:
        logger.info("\n")
        logger.info("╔" + "=" * 58 + "╗")
        logger.info("║  CRYPTOCURRENCY ETL PIPELINE - INTEGRATION TESTS  ║")
        logger.info("╚" + "=" * 58 + "╝")

        # Test 1: CSV Loading
        df = test_csv_loading()

        # Test 2: Data Cleaning
        df_clean = test_data_cleaning(df)

        # Test 3: Feature Engineering
        df_features = test_feature_engineering(df_clean)

        # Test 4: Data Statistics
        test_data_statistics(df_features)

        logger.info("\n" + "=" * 60)
        logger.info("ALL TESTS PASSED ✓")
        logger.info("=" * 60)
        logger.info("\nPhase 5 Ready for Deployment:")
        logger.info("  1. Sample data generated: data/raw/*.csv ✓")
        logger.info("  2. Ingestion pipeline tested ✓")
        logger.info("  3. Processing pipeline tested ✓")
        logger.info("  4. Ready for Docker deployment and warehouse loading")
        logger.info("\nNext Steps:")
        logger.info("  1. docker compose up -d")
        logger.info("  2. python src/ingestion/load_crypto_csvs.py")
        logger.info("  3. python src/processing/process_crypto_data.py")
        logger.info("  4. python src/database/load_processed_to_mariadb.py")

        return True

    except Exception as e:
        logger.error(f"\n✗ TEST FAILED: {e}", exc_info=True)
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
