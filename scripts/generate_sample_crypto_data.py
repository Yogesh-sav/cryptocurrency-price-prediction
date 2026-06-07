#!/usr/bin/env python3
"""
Generate sample cryptocurrency price data for top 10 cryptos (2022-2026).
Creates realistic OHLCV data with volatility patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

# Top 10 cryptocurrencies with realistic price ranges (2022 starting prices)
CRYPTO_CONFIG = {
    "BTC": {"start_price": 19000, "volatility": 0.03, "trend": 0.0002},
    "ETH": {"start_price": 1300, "volatility": 0.035, "trend": 0.00025},
    "BNB": {"start_price": 300, "volatility": 0.032, "trend": 0.00015},
    "ADA": {"start_price": 0.50, "volatility": 0.04, "trend": 0.00012},
    "SOL": {"start_price": 35, "volatility": 0.045, "trend": 0.00020},
    "DOGE": {"start_price": 0.065, "volatility": 0.05, "trend": 0.00008},
    "LTC": {"start_price": 55, "volatility": 0.03, "trend": 0.00010},
    "BCH": {"start_price": 120, "volatility": 0.035, "trend": 0.00005},
    "LINK": {"start_price": 7, "volatility": 0.038, "trend": 0.00018},
    "AVAX": {"start_price": 20, "volatility": 0.042, "trend": 0.00022},
}

def generate_crypto_data(symbol, config, start_date, end_date, num_points):
    """
    Generate realistic OHLCV data using geometric Brownian motion.

    Args:
        symbol: Cryptocurrency symbol
        config: Dict with start_price, volatility, trend
        start_date: Start date (datetime)
        end_date: End date (datetime)
        num_points: Number of trading days

    Returns:
        DataFrame with Date, Open, High, Low, Close, Volume
    """
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    dates = dates[~dates.weekday.isin([5, 6])][:num_points]  # Exclude weekends

    # Geometric Brownian Motion simulation
    dt = 1.0  # Daily
    S0 = config["start_price"]
    mu = config["trend"]
    sigma = config["volatility"]

    np.random.seed(hash(symbol) % 2**32)

    prices = [S0]
    for _ in range(len(dates) - 1):
        Z = np.random.standard_normal()
        S = prices[-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
        prices.append(S)

    data = []
    for i, date in enumerate(dates):
        open_price = prices[i]

        # Intraday volatility
        intraday_vol = np.random.normal(1.0, sigma)
        high = open_price * intraday_vol * np.random.uniform(1.0, 1.02)
        low = open_price * intraday_vol * np.random.uniform(0.98, 1.0)
        close = np.random.uniform(low, high)

        # Volume (realistic trading patterns)
        base_volume = 1000000 * (config["start_price"] / S0)  # Adjusted for current price
        volume = base_volume * np.random.uniform(0.8, 1.5)

        data.append({
            "Date": date.strftime("%Y-%m-%d"),
            "Open": round(open_price, 8),
            "High": round(high, 8),
            "Low": round(low, 8),
            "Close": round(close, 8),
            "Volume": round(volume, 2),
        })

    return pd.DataFrame(data)

def main():
    """Generate all cryptocurrency CSV files."""
    output_dir = Path(__file__).parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    start_date = datetime(2022, 1, 1)
    end_date = datetime(2026, 5, 28)
    num_days = (end_date - start_date).days

    print(f"Generating cryptocurrency data from {start_date.date()} to {end_date.date()}")
    print(f"Total trading days: ~{num_days // 7 * 5} (excluding weekends)")
    print()

    for symbol, config in CRYPTO_CONFIG.items():
        print(f"Generating {symbol}...", end=" ", flush=True)

        df = generate_crypto_data(
            symbol,
            config,
            start_date,
            end_date,
            num_days
        )

        output_file = output_dir / f"{symbol}.csv"
        df.to_csv(output_file, index=False)

        print(f"✓ {len(df)} rows → {output_file.name}")

    print("\n" + "="*60)
    print("Sample data generated successfully!")
    print("="*60)

    # Show sample
    sample_file = output_dir / "BTC.csv"
    sample_df = pd.read_csv(sample_file)
    print("\nSample (BTC first 5 rows):")
    print(sample_df.head())

if __name__ == "__main__":
    main()
