import pandas as pd
import psycopg2
from sqlalchemy import create_engine

DB_CONFIG = {
    "dbname": "crypto_mlops",
    "user": "postgres",
    "password": "Crypto123",
    "host": "localhost",
    "port": 5432
}

DATABASE_URL = (
    f"postgresql://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
    f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}"
)

engine = create_engine(DATABASE_URL)


def process_data():
    print("Loading data from PostgreSQL...")

    query = """
    SELECT *
    FROM crypto_prices
    """

    df = pd.read_sql(query, engine)

    print(f"Loaded {len(df)} rows")

    # convert timestamp
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")

    # sort data
    df = df.sort_values(["symbol", "datetime"])

    # moving averages
    df["ma_7"] = (
        df.groupby("symbol")["close"]
        .transform(lambda x: x.rolling(window=7).mean())
    )

    df["ma_30"] = (
        df.groupby("symbol")["close"]
        .transform(lambda x: x.rolling(window=30).mean())
    )

    # daily returns
    df["daily_return"] = (
        df.groupby("symbol")["close"]
        .pct_change()
    )

    # future prediction target
    df["target_next_close"] = (
        df.groupby("symbol")["close"]
        .shift(-1)
    )

    # remove null rows
    df = df.dropna()

    print(df.head())

    # save processed dataset
    df.to_csv("data/processed/processed_crypto_data.csv", index=False)

    print("Processed dataset saved successfully.")


if __name__ == "__main__":
    process_data()
