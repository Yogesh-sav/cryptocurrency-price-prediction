import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH = "data/processed/processed_crypto_data.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


def load_full_data():
    print("Loading full dataset...")

    df = pd.read_csv(DATA_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.dropna()
    df = df.sort_values(["symbol", "datetime"])

    print(f"Full dataset loaded: {len(df)} rows")
    return df


def time_based_split(series, train_ratio=0.8):
    split_index = int(len(series) * train_ratio)

    train = series.iloc[:split_index]
    test = series.iloc[split_index:]

    return train, test


def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return mae, mse, rmse, r2


def train_single_arima(train, test, order):
    try:
        model = ARIMA(train, order=order)
        model_fit = model.fit()

        predictions = model_fit.forecast(steps=len(test))

        mae, mse, rmse, r2 = evaluate_model(test, predictions)

        return {
            "order": order,
            "model": model_fit,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        }

    except Exception as e:
        print(f"ARIMA{order} failed: {e}")
        return None


def arima_grid_search(train, test):
    orders = [
        (1, 1, 1),
        (2, 1, 1),
        (2, 1, 2),
        (3, 1, 1),
        (3, 1, 2),
        (5, 1, 0),
        (5, 1, 1)
    ]

    all_results = []
    best_result = None

    for order in orders:
        print(f"Training ARIMA{order}...")

        result = train_single_arima(train, test, order)

        if result is not None:
            all_results.append(result)

            print(f"RMSE: {result['RMSE']:.4f} | R2: {result['R2']:.4f}")

            if best_result is None or result["RMSE"] < best_result["RMSE"]:
                best_result = result

    return best_result, all_results


def retraining_decision(best_result, threshold=0.5):
    if best_result["R2"] < threshold:
        status = "Retraining Triggered"
        print("Performance below threshold. Retraining trigger activated.")
    else:
        status = "Performance Acceptable"
        print("Performance is acceptable.")

    return status


def train_arima_for_coin(df, symbol):
    print("\n" + "=" * 60)
    print(f"TRAINING ARIMA FOR {symbol}")
    print("=" * 60)

    coin_df = df[df["symbol"] == symbol].copy()
    coin_df = coin_df.sort_values("datetime")
    coin_df = coin_df.set_index("datetime")

    print(f"{symbol} rows: {len(coin_df)}")

    if len(coin_df) < 100:
        print(f"Skipping {symbol}: not enough data")
        return None

    series = coin_df["close"]

    train, test = time_based_split(series)

    print(f"Training rows: {len(train)}")
    print(f"Testing rows: {len(test)}")

    best_result, all_results = arima_grid_search(train, test)

    if best_result is None:
        print(f"No successful ARIMA model for {symbol}")
        return None

    status = retraining_decision(best_result, threshold=0.5)

    model_path = f"{MODEL_DIR}/best_arima_{symbol}.pkl"
    joblib.dump(best_result["model"], model_path)

    print(f"Best model saved: {model_path}")
    print(f"Best Order: {best_result['order']}")
    print(f"Best RMSE : {best_result['RMSE']:.4f}")
    print(f"Best R2   : {best_result['R2']:.4f}")

    return {
        "symbol": symbol,
        "best_order": best_result["order"],
        "MAE": best_result["MAE"],
        "MSE": best_result["MSE"],
        "RMSE": best_result["RMSE"],
        "R2": best_result["R2"],
        "status": status,
        "model_path": model_path
    }


def main():
    df = load_full_data()

    # Test with only 3 coins first
    SELECTED_SYMBOLS = [
        "BITCOIN",
        "ETHEREUM",
        "SOLANA"
    ]

    # Later, to train all coins, replace above with:
    # SELECTED_SYMBOLS = df["symbol"].unique()

    final_results = []

    for symbol in SELECTED_SYMBOLS:
        result = train_arima_for_coin(df, symbol)

        if result is not None:
            final_results.append(result)

    results_df = pd.DataFrame(final_results)

    results_path = f"{MODEL_DIR}/arima_all_coin_results.csv"
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 60)
    print("ARIMA TRAINING COMPLETED")
    print("=" * 60)
    print(f"Results saved at: {results_path}")


if __name__ == "__main__":
    main()
