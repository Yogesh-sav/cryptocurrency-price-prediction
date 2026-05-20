import os
import joblib
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------
# Paths
# -----------------------------
DATA_PATH = "data/processed/processed_crypto_data.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# -----------------------------
# Load data
# -----------------------------
print("Loading processed dataset...")
df = pd.read_csv(DATA_PATH)

print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# Convert datetime
df["datetime"] = pd.to_datetime(df["datetime"])

# Sort by time
df = df.sort_values("datetime")

# Remove missing values
df = df.dropna()

print(f"After cleaning: {df.shape[0]} rows")


# -----------------------------
# Features and target
# -----------------------------
features = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "ma_7",
    "ma_30",
    "daily_return"
]

target = "target_next_close"

X = df[features]
y = df[target]


# -----------------------------
# Time-based train-test split
# -----------------------------
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")


# -----------------------------
# Evaluation function
# -----------------------------
def evaluate_model(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"\n{model_name} Results")
    print("-" * 30)
    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    return {
        "model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


# -----------------------------
# Training Linear Regression
# -----------------------------
print("\nTraining Linear Regression...")
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

linear_results = evaluate_model(
    "Linear Regression",
    y_test,
    linear_predictions
)

joblib.dump(linear_model, f"{MODEL_DIR}/linear_regression_model.pkl")
print("Linear Regression model saved.")


# -----------------------------
# Traiing Random Forest
# -----------------------------
print("\nTraining Random Forest Regressor...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_results = evaluate_model(
    "Random Forest Regressor",
    y_test,
    rf_predictions
)

joblib.dump(rf_model, f"{MODEL_DIR}/random_forest_model.pkl")
print("Random Forest model saved.")


# -----------------------------
# Saving evaluation results
# -----------------------------
results_df = pd.DataFrame([linear_results, rf_results])
results_df.to_csv(f"{MODEL_DIR}/model_evaluation_results.csv", index=False)

print("\nModel evaluation results saved.")
print("Training completed successfully.")
