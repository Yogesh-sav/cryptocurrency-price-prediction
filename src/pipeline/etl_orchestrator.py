"""
Complete ETL pipeline orchestrator.
Runs ingestion -> processing -> warehouse loading in sequence.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ingestion.load_crypto_csvs import (
    load_csv_files,
    load_to_staging_table,
    validate_staging_data,
)
from src.processing.process_crypto_data import (
    load_raw_data_from_staging,
    validate_and_clean_data,
    engineer_features,
    validate_features,
    load_processed_to_staging_table,
)
from src.database.load_processed_to_mariadb import (
    load_fact_table,
    verify_warehouse_load,
)
from src.database.connection import check_connection, test_columnstore_support

logger = logging.getLogger(__name__)

class ETLPipeline:
    """End-to-end ETL pipeline for cryptocurrency data."""

    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.status = "NOT_STARTED"
        self.results = {
            "ingestion": None,
            "processing": None,
            "warehouse_load": None,
            "verification": None,
        }

    def run(self) -> bool:
        """Run complete ETL pipeline."""
        self.start_time = datetime.now()
        logger.info("=" * 80)
        logger.info("CRYPTOCURRENCY ETL PIPELINE STARTED")
        logger.info("=" * 80)

        # Pre-flight checks
        if not self._preflight_checks():
            self.status = "FAILED_PREFLIGHT"
            return False

        # Step 1: Ingestion
        if not self._run_ingestion():
            self.status = "FAILED_INGESTION"
            return False

        # Step 2: Processing
        if not self._run_processing():
            self.status = "FAILED_PROCESSING"
            return False

        # Step 3: Warehouse Loading
        if not self._run_warehouse_load():
            self.status = "FAILED_WAREHOUSE_LOAD"
            return False

        self.status = "SUCCESS"
        self.end_time = datetime.now()

        logger.info("=" * 80)
        logger.info("ETL PIPELINE COMPLETED SUCCESSFULLY")
        logger.info(f"Duration: {(self.end_time - self.start_time).total_seconds():.1f} seconds")
        logger.info("=" * 80)

        self._print_summary()
        return True

    def _preflight_checks(self) -> bool:
        """Verify system is ready for ETL."""
        logger.info("Running preflight checks...")

        # Check database connection
        if not check_connection():
            logger.error("Cannot connect to database")
            return False

        logger.info("✓ Database connection OK")

        # Check ColumnStore support
        if not test_columnstore_support():
            logger.warning("ColumnStore engine not detected (may use InnoDB fallback)")

        logger.info("✓ Preflight checks passed")
        return True

    def _run_ingestion(self) -> bool:
        """Step 1: CSV ingestion."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: DATA INGESTION")
        logger.info("=" * 80)

        try:
            # Load CSVs
            df, metadata = load_csv_files()
            if df.empty:
                logger.error("Failed to load CSV files")
                self.results["ingestion"] = {"status": "FAILED", "reason": "Empty data"}
                return False

            logger.info(f"Loaded {len(df)} rows from {metadata['files_loaded']} CSV files")
            logger.info(f"Coins: {', '.join(sorted(metadata['coins']))}")

            # Load to staging table
            if not load_to_staging_table(df):
                logger.error("Failed to load to staging table")
                self.results["ingestion"] = {"status": "FAILED", "reason": "Database insert failed"}
                return False

            # Validate staging data
            is_valid, validation_report = validate_staging_data()
            if not is_valid:
                logger.error(f"Data validation failed: {validation_report}")
                self.results["ingestion"] = {"status": "FAILED", "reason": "Validation failed"}
                return False

            logger.info("✓ Ingestion completed successfully")
            self.results["ingestion"] = {
                "status": "SUCCESS",
                "rows_loaded": len(df),
                "coins": metadata["coins"],
                "validation": validation_report,
            }
            return True

        except Exception as e:
            logger.error(f"Ingestion pipeline error: {e}")
            self.results["ingestion"] = {"status": "FAILED", "reason": str(e)}
            return False

    def _run_processing(self) -> bool:
        """Step 2: Feature engineering."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: FEATURE ENGINEERING")
        logger.info("=" * 80)

        try:
            # Load raw data from staging
            df = load_raw_data_from_staging()
            if df.empty:
                logger.error("Failed to load raw data from staging")
                self.results["processing"] = {"status": "FAILED", "reason": "Empty staging data"}
                return False

            logger.info(f"Loaded {len(df)} rows from staging table")

            # Clean data
            df = validate_and_clean_data(df)
            logger.info(f"After cleaning: {len(df)} rows")

            # Engineer features
            df = engineer_features(df)
            logger.info(f"Engineered features for {len(df)} rows")

            # Validate features
            is_valid, validation_report = validate_features(df)
            if not is_valid:
                logger.error(f"Feature validation failed: {validation_report}")
                self.results["processing"] = {"status": "FAILED", "reason": "Feature validation"}
                return False

            # Load to staging table
            if not load_processed_to_staging_table(df):
                logger.error("Failed to load processed data to staging")
                self.results["processing"] = {"status": "FAILED", "reason": "Database insert"}
                return False

            logger.info("✓ Processing completed successfully")
            self.results["processing"] = {
                "status": "SUCCESS",
                "rows_processed": len(df),
                "features_engineered": [
                    "daily_return",
                    "ma_7",
                    "ma_30",
                    "volatility_30",
                    "high_low_ratio",
                    "target_next_close",
                ],
                "validation": validation_report,
            }
            return True

        except Exception as e:
            logger.error(f"Processing pipeline error: {e}")
            self.results["processing"] = {"status": "FAILED", "reason": str(e)}
            return False

    def _run_warehouse_load(self) -> bool:
        """Step 3: Load to warehouse fact table."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: WAREHOUSE LOADING")
        logger.info("=" * 80)

        try:
            # Load fact table
            success, load_stats = load_fact_table()
            if not success:
                logger.error("Failed to load fact table")
                self.results["warehouse_load"] = {"status": "FAILED", "reason": "Load failed"}
                return False

            logger.info(f"Loaded {load_stats['rows_inserted']} rows to fact table")
            logger.info(f"Skipped {load_stats['rows_skipped_duplicates']} duplicate rows")

            # Verify warehouse
            verification = verify_warehouse_load()

            logger.info(f"✓ Warehouse contains {verification['total_fact_rows']} total rows")
            logger.info(f"✓ Coins: {', '.join(verification['coins_loaded'])}")

            if verification.get("quality_issues"):
                logger.warning("Quality issues detected:")
                for issue in verification["quality_issues"]:
                    logger.warning(f"  - {issue}")

            logger.info("✓ Warehouse loading completed")
            self.results["warehouse_load"] = {
                "status": "SUCCESS",
                "rows_inserted": load_stats["rows_inserted"],
                "stats": load_stats,
                "verification": verification,
            }
            return True

        except Exception as e:
            logger.error(f"Warehouse loading error: {e}")
            self.results["warehouse_load"] = {"status": "FAILED", "reason": str(e)}
            return False

    def _print_summary(self):
        """Print ETL execution summary."""
        logger.info("\n" + "=" * 80)
        logger.info("ETL PIPELINE SUMMARY")
        logger.info("=" * 80)

        for step, result in self.results.items():
            if result is None:
                continue

            status = result.get("status", "UNKNOWN")
            logger.info(f"\n{step.upper()}: {status}")

            if status == "SUCCESS":
                for key, value in result.items():
                    if key != "status" and not isinstance(value, (dict, list)):
                        logger.info(f"  {key}: {value}")

            elif status == "FAILED":
                logger.error(f"  Reason: {result.get('reason', 'Unknown')}")

        logger.info("\n" + "=" * 80)

def main():
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    pipeline = ETLPipeline()
    success = pipeline.run()

    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
