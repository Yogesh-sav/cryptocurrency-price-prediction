"""Shared cryptocurrency allowlist for the MLOps pipeline."""

from typing import Dict, List


SELECTED_COINS: Dict[str, str] = {
    "BTC": "Bitcoin",
    "ETH": "Ethereum",
    "BNB": "Binance Coin",
    "ADA": "Cardano",
    "SOL": "Solana",
    "DOGE": "Dogecoin",
    "LTC": "Litecoin",
    "LINK": "Chainlink",
    "AVAX": "Avalanche",
    "DOT": "Polkadot",
}

SELECTED_COIN_SYMBOLS: List[str] = list(SELECTED_COINS.keys())
