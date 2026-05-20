import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


DATA_PATH = "data/processed/processed_crypto_data.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime")
df = df.dropna()

print(f"Dataset loaded: {len(df)} rows")

# Use close price for LSTM time-series forecasting
data = df[["close"]].values

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Save scaler
joblib.dump(scaler, f"{MODEL_DIR}/lstm_scaler.pkl")

# Create sequences
def create_sequences(data, sequence_length=60):
    X = []
    y = []

    for i in range(sequence_length, len(data)):
        X.append(data[i-sequence_length:i, 0])
        y.append(data[i, 0])

    return np.array(X), np.array(y)


sequence_length = 60

X, y = create_sequences(scaled_data, sequence_length)

X = X.reshape((X.shape[0], X.shape[1], 1))

print(f"Input shape: {X.shape}")

# Time-based split
split_index = int(len(X) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Build LSTM model
print("\nTraining LSTM model...")

model = Sequential()

model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model.add(Dropout(0.2))

model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))

model.add(Dense(25))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# Predict
predictions = model.predict(X_test)

# Convert back to original price scale
predictions = scaler.inverse_transform(predictions)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# Evaluation
mae = mean_absolute_error(y_test_actual, predictions)
mse = mean_squared_error(y_test_actual, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_actual, predictions)

print("\nLSTM Results")
print("-" * 30)
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# Save model
model.save(f"{MODEL_DIR}/lstm_model.keras")

# Save result
results = pd.DataFrame([{
    "model": "LSTM",
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2": r2
}])

results.to_csv(f"{MODEL_DIR}/lstm_evaluation_results.csv", index=False)

print("\nLSTM model saved.")
print("Training completed successfully.")
