import os
import pandas as pd
import psycopg2

DB_CONFIG = {
    "dbname": "crypto_mlops",
    "user": "postgres",
    "password": "Crypto123",
    "host": "localhost",
    "port": 5432
}

RAW_DATA_PATH = "data/raw"


def load_csv_file(file_path, symbol):
    print(f"Reading {file_path}")

    df = pd.read_csv(file_path)

    # clean column names
    df.columns = [col.lower().strip() for col in df.columns]

    # remove rows with missing dates
    df = df.dropna(subset=["date"])

    # convert date safely
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # remove invalid dates
    df = df.dropna(subset=["date"])

    # remove rows with missing important values
    required_cols = ["open", "high", "low", "close", "volume"]

    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required_cols)

    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    inserted_rows = 0

    for _, row in df.iterrows():
        try:
            cur.execute("""
                INSERT INTO crypto_prices
                (symbol, timestamp, open, high, low, close, volume, source)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                symbol,
                int(row["date"].timestamp()),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row["volume"]),
                "kaggle_csv"
            ))

            inserted_rows += 1

        except Exception as e:
            print(f"Skipping bad row: {e}")

    conn.commit()

    cur.close()
    conn.close()

    print(f"Inserted {inserted_rows} rows for {symbol}")


def main():
    csv_files = [f for f in os.listdir(RAW_DATA_PATH) if f.endswith(".csv")]

    print(f"Found {len(csv_files)} CSV files")

    for file_name in csv_files:
        symbol = file_name.replace(".csv", "").upper()
        file_path = os.path.join(RAW_DATA_PATH, file_name)

        print(f"\nLoading {symbol}...")
        load_csv_file(file_path, symbol)

    print("\nAll datasets loaded successfully.")


if __name__ == "__main__":
    main()
