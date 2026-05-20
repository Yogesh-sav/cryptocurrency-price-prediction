import requests
import psycopg2

COINS = ["BTC-USD", "ETH-USD", "SOL-USD", "ADA-USD", "DOGE-USD", "XRP-USD", "LTC-USD"]

DB_CONFIG = {
    "dbname": "crypto_mlops",
    "user": "postgres",
    "password": "Crypto123",
    "host": "localhost",
    "port": 5432
}

def fetch_coinbase_data(symbol):
    url = f"https://api.exchange.coinbase.com/products/{symbol}/candles"
    params = {"granularity": 3600}
    headers = {"User-Agent": "crypto-mlops-project"}

    response = requests.get(url, params=params, headers=headers)
    response.raise_for_status()

    return response.json()

def save_to_postgres(symbol, rows):
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    for row in rows:
        timestamp, low, high, open_price, close, volume = row

        cur.execute("""
            INSERT INTO crypto_prices
            (symbol, timestamp, open, high, low, close, volume, source)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            symbol,
            timestamp,
            open_price,
            high,
            low,
            close,
            volume,
            "coinbase"
        ))

    conn.commit()
    cur.close()
    conn.close()

def main():
    for symbol in COINS:
        print(f"Fetching {symbol}...")
        data = fetch_coinbase_data(symbol)
        save_to_postgres(symbol, data)
        print(f"Saved {len(data)} rows for {symbol}")

if __name__ == "__main__":
    main()
