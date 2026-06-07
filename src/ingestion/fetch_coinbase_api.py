"""
Coinbase API ingestion pipeline.

Fetches recent daily candle data from Coinbase Exchange API and inserts
only new rows into stg_crypto_raw. This complements the historical CSV
dataset with recent/live market data.
"""

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import requests
from sqlalchemy import text

from src.database.connection import get_db_context
from src.coins import SELECTED_COIN_SYMBOLS


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

BASE_URL = "https://api.exchange.coinbase.com"

COINBASE_PRODUCTS: Dict[str, str] = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "BNB": "BNB-USD",
    "ADA": "ADA-USD",
    "SOL": "SOL-USD",
    "DOGE": "DOGE-USD",
    "LTC": "LTC-USD",
    "LINK": "LINK-USD",
    "AVAX": "AVAX-USD",
    "DOT": "DOT-USD",
}

GRANULARITY_SECONDS = 86400
REQUEST_DELAY_SECONDS = 1


def get_latest_loaded_date(symbol: str) -> Optional[datetime]:
    """
    Get the latest date already stored for a symbol in the raw staging table.
    """
    with get_db_context() as session:
        result = session.execute(
            text("""
                SELECT MAX(STR_TO_DATE(date_str, '%Y-%m-%d'))
                FROM crypto_mlops.stg_crypto_raw
                WHERE symbol = :symbol
            """),
            {"symbol": symbol},
        ).scalar()

    if result is None:
        return None

    return datetime.combine(result, datetime.min.time(), tzinfo=timezone.utc)


def fetch_coinbase_candles(product_id: str, start: datetime, end: datetime) -> List[list]:
    """
    Fetch daily candle data from Coinbase.

    Coinbase candle format:
    [time, low, high, open, close, volume]
    """
    url = f"{BASE_URL}/products/{product_id}/candles"

    params = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "granularity": GRANULARITY_SECONDS,
    }

    response = requests.get(url, params=params, timeout=30)

    if response.status_code == 404:
        logger.warning("%s not available on Coinbase. Skipping.", product_id)
        return []

    response.raise_for_status()
    data = response.json()

    if not isinstance(data, list):
        logger.warning("Unexpected response for %s: %s", product_id, data)
        return []

    return data


def row_exists(symbol: str, date_str: str) -> bool:
    """
    Check whether a symbol/date already exists in stg_crypto_raw.
    """
    with get_db_context() as session:
        result = session.execute(
            text("""
                SELECT 1
                FROM crypto_mlops.stg_crypto_raw
                WHERE symbol = :symbol AND date_str = :date_str
                LIMIT 1
            """),
            {"symbol": symbol, "date_str": date_str},
        ).scalar()

    return result is not None


def insert_candles(symbol: str, candles: List[list]) -> int:
    """
    Insert only non-duplicate candles into stg_crypto_raw.
    """
    inserted = 0

    with get_db_context() as session:
        for candle in candles:
            try:
                timestamp, low, high, open_price, close_price, volume = candle
                candle_date = datetime.fromtimestamp(
                    int(timestamp), tz=timezone.utc
                ).strftime("%Y-%m-%d")

                if row_exists(symbol, candle_date):
                    continue

                session.execute(
                    text("""
                        INSERT INTO crypto_mlops.stg_crypto_raw
                        (symbol, date_str, open_price, high_price, low_price, close_price, volume)
                        VALUES
                        (:symbol, :date_str, :open_price, :high_price, :low_price, :close_price, :volume)
                    """),
                    {
                        "symbol": symbol,
                        "date_str": candle_date,
                        "open_price": float(open_price),
                        "high_price": float(high),
                        "low_price": float(low),
                        "close_price": float(close_price),
                        "volume": float(volume),
                    },
                )

                inserted += 1

            except Exception as e:
                logger.warning("Skipping bad candle for %s: %s", symbol, e)

    return inserted


def fetch_and_store_symbol(symbol: str, days_back: int = 30) -> int:
    """
    Fetch and store recent Coinbase candles for one selected symbol.
    """
    product_id = COINBASE_PRODUCTS.get(symbol)

    if not product_id:
        logger.warning("No Coinbase product mapping for %s. Skipping.", symbol)
        return 0

    latest_date = get_latest_loaded_date(symbol)
    end = datetime.now(timezone.utc)

    if latest_date:
        start = latest_date + timedelta(days=1)
    else:
        start = end - timedelta(days=days_back)

    if start >= end:
        logger.info("%s already up to date. Latest loaded date: %s", symbol, latest_date)
        return 0

    logger.info("Fetching %s from %s to %s using %s", symbol, start.date(), end.date(), product_id)

    candles = fetch_coinbase_candles(product_id, start, end)
    inserted = insert_candles(symbol, candles)

    logger.info("%s inserted rows: %s", symbol, inserted)
    return inserted


def main() -> bool:
    """
    Main Coinbase API ingestion process.
    """
    logger.info("Starting Coinbase API ingestion")

    total_inserted = 0

    for symbol in SELECTED_COIN_SYMBOLS:
        try:
            inserted = fetch_and_store_symbol(symbol)
            total_inserted += inserted
            time.sleep(REQUEST_DELAY_SECONDS)

        except requests.exceptions.RequestException as e:
            logger.error("Coinbase request failed for %s: %s", symbol, e)

        except Exception as e:
            logger.error("Unexpected error for %s: %s", symbol, e)

    logger.info("Coinbase API ingestion completed. Total inserted rows: %s", total_inserted)
    return True


if __name__ == "__main__":
    main()
