"""
FastAPI application for cryptocurrency price prediction service.
Serves models trained by the MLOps pipeline with real-time predictions.
"""

import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
from sqlalchemy import bindparam, text

from src.coins import SELECTED_COIN_SYMBOLS
from src.database.connection import get_db_context
from src.monitoring.metrics_exporter import (
    REGISTRY,
    metrics_middleware,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="Cryptocurrency Price Prediction API",
    description="MLOps-powered API for real-time crypto price forecasting",
    version="1.0.0",
)

# Add metrics middleware
app.middleware("http")(metrics_middleware)

# Global model cache
MODEL_CACHE = {}
MODELS_DIR = Path("models")
PREDICTION_MODEL_TYPES = {"LinearRegression", "RandomForest", "XGBoost"}
MODEL_NAME_ALIASES = {
    "linearregression": "LinearRegression",
    "linear_regression": "LinearRegression",
    "randomforest": "RandomForest",
    "random_forest": "RandomForest",
    "xgboost": "XGBoost",
    "arima": "ARIMA",
    "lstm": "LSTM",
}


def normalize_model_type(model_type: str) -> str:
    """Normalize request/file model names to the trainer model names."""
    key = model_type.replace("-", "_").replace(" ", "_").lower()
    return MODEL_NAME_ALIASES.get(key, model_type)


class PredictionRequest(BaseModel):
    """Request schema for price predictions."""
    coin_symbol: str = Field(..., json_schema_extra={"example": "BTC"})
    days_ahead: int = Field(
        default=1,
        ge=1,
        le=30,
        description="Number of days ahead to predict (1-30)"
    )
    model_type: Optional[str] = Field(
        default="RandomForest",
        description="Served model type: LinearRegression, RandomForest, or XGBoost"
    )


class PredictionResponse(BaseModel):
    """Response schema for predictions."""
    coin_symbol: str
    model_type: str
    predicted_price: float
    confidence_interval: Dict[str, float]
    last_known_price: float
    prediction_date: str
    confidence_score: float = Field(description="Model confidence (0-1)")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    models_loaded: int
    available_coins: List[str]


# Model loading functions
def load_model(coin_symbol: str, model_type: str = "RandomForest") -> Optional[object]:
    """
    Load trained model from disk with caching.

    Args:
        coin_symbol: Cryptocurrency ticker
        model_type: Type of model (LinearRegression, RandomForest, XGBoost)

    Returns:
        Loaded model object or None
    """
    coin_symbol = coin_symbol.upper()
    model_type = normalize_model_type(model_type)
    cache_key = f"{coin_symbol}-{model_type}"

    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    # Try to load model file
    model_path = MODELS_DIR / f"{coin_symbol}_{model_type.lower()}_model.joblib"

    if not model_path.exists():
        logger.warning(f"Model not found: {model_path}")
        return None

    try:
        model = joblib.load(model_path)
        MODEL_CACHE[cache_key] = model
        logger.info(f"Loaded model: {cache_key}")
        return model

    except Exception as e:
        logger.error(f"Error loading model {cache_key}: {e}")
        return None


def get_latest_coin_data(coin_id: int, days: int = 30) -> Optional[pd.DataFrame]:
    """
    Get latest cryptocurrency data from database.

    Args:
        coin_id: Database coin_id
        days: Number of days to retrieve

    Returns:
        DataFrame with features or None
    """
    try:
        with get_db_context() as session:
            result = session.execute(
                text("""
                    WITH latest_date AS (
                        SELECT MAX(t2.full_date) AS max_date
                        FROM crypto_mlops.fact_crypto_prices f2
                        JOIN crypto_mlops.dim_time t2 ON f2.time_id = t2.time_id
                        WHERE f2.coin_id = :coin_id
                    )
                    SELECT
                        t.full_date as date,
                        f.close_price,
                        f.open_price,
                        f.high_price,
                        f.low_price,
                        f.volume,
                        f.daily_return,
                        f.ma_7,
                        f.ma_30,
                        f.volatility_30,
                        f.high_low_ratio
                    FROM crypto_mlops.fact_crypto_prices f
                    JOIN crypto_mlops.dim_time t ON f.time_id = t.time_id
                    JOIN latest_date ld
                    WHERE f.coin_id = :coin_id
                        AND t.full_date <= ld.max_date
                    ORDER BY t.full_date DESC
                    LIMIT :days
                """),
                {"coin_id": coin_id, "days": days},
            ).fetchall()

            if not result:
                return None

            columns = [
                "date", "close_price", "open_price", "high_price", "low_price",
                "volume", "daily_return", "ma_7", "ma_30", "volatility_30", "high_low_ratio"
            ]
            df = pd.DataFrame(result, columns=columns)
            df["date"] = pd.to_datetime(df["date"])

            return df

    except Exception as e:
        logger.error(f"Error fetching coin data: {e}")
        return None


def prepare_prediction_features(df: pd.DataFrame) -> Optional[np.ndarray]:
    """
    Prepare features for model prediction.

    Args:
        df: DataFrame with raw data

    Returns:
        Feature array or None
    """
    if df is None or df.empty:
        return None

    try:
        feature_cols = [
            "open_price", "high_price", "low_price", "volume",
            "daily_return", "ma_7", "ma_30", "volatility_30", "high_low_ratio"
        ]

        # Use latest row as features
        features = df[feature_cols].iloc[0].values.astype(np.float32)

        return features.reshape(1, -1)

    except Exception as e:
        logger.error(f"Error preparing features: {e}")
        return None


def get_coin_id(coin_symbol: str) -> Optional[int]:
    """Get coin_id from symbol."""
    coin_symbol = coin_symbol.upper()
    if coin_symbol not in SELECTED_COIN_SYMBOLS:
        return None

    try:
        with get_db_context() as session:
            result = session.execute(
                text("SELECT coin_id FROM crypto_mlops.dim_coin WHERE symbol = :symbol"),
                {"symbol": coin_symbol},
            ).fetchone()

            return result[0] if result else None

    except Exception as e:
        logger.error(f"Error getting coin_id: {e}")
        return None


# API Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    Returns service status and available models.
    """
    try:
        # Get list of coins from database
        with get_db_context() as session:
            coins_result = session.execute(
                text("""
                    SELECT DISTINCT symbol
                    FROM crypto_mlops.dim_coin
                    WHERE symbol IN :symbols
                    ORDER BY symbol
                """).bindparams(bindparam("symbols", expanding=True)),
                {"symbols": SELECTED_COIN_SYMBOLS},
            ).fetchall()

            available_coins = [coin[0] for coin in coins_result]

        return HealthResponse(
            status="healthy",
            timestamp=datetime.utcnow().isoformat(),
            models_loaded=len(MODEL_CACHE),
            available_coins=available_coins,
        )

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unavailable")


@app.post("/predict", response_model=PredictionResponse)
async def predict_price(request: PredictionRequest):
    """
    Generate price prediction for cryptocurrency.

    Args:
        request: PredictionRequest with coin_symbol and model_type

    Returns:
        PredictionResponse with predicted price and confidence
    """
    try:
        coin_symbol = request.coin_symbol.upper()
        model_type = normalize_model_type(request.model_type or "RandomForest")

        if model_type not in PREDICTION_MODEL_TYPES:
            raise HTTPException(
                status_code=400,
                detail=(
                    "The API serves tabular prediction models only: "
                    "LinearRegression, RandomForest, or XGBoost. "
                    "ARIMA and LSTM are trained and tracked in MLflow for comparison."
                ),
            )

        # Validate coin exists
        coin_id = get_coin_id(coin_symbol)
        if not coin_id:
            raise HTTPException(
                status_code=404,
                detail=f"Coin {coin_symbol} not found in selected 10-coin universe"
            )

        # Load model
        model = load_model(coin_symbol, model_type)
        if not model:
            raise HTTPException(
                status_code=404,
                detail=f"Model {model_type} for {coin_symbol} not found"
            )

        # Get latest data
        df = get_latest_coin_data(coin_id, days=30)
        if df is None or df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No recent data for {coin_symbol}"
            )

        # Prepare features
        X = prepare_prediction_features(df)
        if X is None:
            raise HTTPException(
                status_code=500,
                detail="Failed to prepare features"
            )

        # Make prediction
        predicted_price = model.predict(X)[0]
        last_known_price = df["close_price"].iloc[0]

        # Calculate confidence interval (simplified: ±5% for demo)
        confidence_interval = {
            "lower": float(predicted_price * 0.95),
            "upper": float(predicted_price * 1.05),
            "mid": float(predicted_price),
        }

        # Confidence score (mock: based on model type)
        confidence_score = 0.85 if model_type in {"RandomForest", "XGBoost"} else 0.75

        logger.info(
            f"Prediction for {coin_symbol}: "
            f"${predicted_price:.2f} (confidence: {confidence_score:.2%})"
        )

        return PredictionResponse(
            coin_symbol=coin_symbol,
            model_type=model_type,
            predicted_price=float(predicted_price),
            confidence_interval=confidence_interval,
            last_known_price=float(last_known_price),
            prediction_date=(datetime.utcnow() + timedelta(days=request.days_ahead)).isoformat(),
            confidence_score=confidence_score,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.get("/models")
async def list_models() -> Dict[str, List[str]]:
    """
    List all available models by coin.

    Returns:
        Dict mapping coin symbols to available model types
    """
    try:
        models_by_coin = {}

        for model_file in MODELS_DIR.glob("*_model.joblib"):
            # Parse filename: {COIN}_{MODEL}_model.joblib
            parts = model_file.stem.replace("_model", "").rsplit("_", 1)
            if len(parts) == 2:
                coin, model_type = parts
                if coin not in SELECTED_COIN_SYMBOLS:
                    continue
                if coin not in models_by_coin:
                    models_by_coin[coin] = []
                models_by_coin[coin].append(normalize_model_type(model_type))

        return models_by_coin

    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(status_code=500, detail="Failed to list models")


@app.get("/coins")
async def list_coins() -> Dict[str, List[str]]:
    """
    List all available cryptocurrencies.

    Returns:
        Dict with list of coin symbols
    """
    try:
        with get_db_context() as session:
            coins_result = session.execute(
                text("""
                    SELECT symbol
                    FROM crypto_mlops.dim_coin
                    WHERE symbol IN :symbols
                    ORDER BY symbol
                """).bindparams(bindparam("symbols", expanding=True)),
                {"symbols": SELECTED_COIN_SYMBOLS},
            ).fetchall()

            coins = [coin[0] for coin in coins_result]
            return {"coins": coins}

    except Exception as e:
        logger.error(f"Error listing coins: {e}")
        raise HTTPException(status_code=500, detail="Failed to list coins")


@app.get("/")
async def root():
    """Root endpoint with API documentation."""
    return {
        "service": "Cryptocurrency Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health (GET)",
            "predict": "/predict (POST)",
            "models": "/models (GET)",
            "coins": "/coins (GET)",
            "metrics": "/metrics (GET)",
            "docs": "/docs (Swagger UI)",
        },
    }


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    from prometheus_client import generate_latest
    from fastapi.responses import Response

    return Response(generate_latest(REGISTRY), media_type="text/plain")


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    logger.info("FastAPI startup: Initializing model cache...")

    try:
        # Pre-load all available models
        for model_file in MODELS_DIR.glob("*_model.joblib"):
            try:
                parts = model_file.stem.replace("_model", "").rsplit("_", 1)
                if len(parts) == 2:
                    coin, model_type = parts
                    normalized_model_type = normalize_model_type(model_type)
                    if coin in SELECTED_COIN_SYMBOLS:
                        MODEL_CACHE[f"{coin}-{normalized_model_type}"] = joblib.load(model_file)
                logger.info(f"Pre-loaded: {model_file.name}")
            except Exception as e:
                logger.warning(f"Failed to pre-load {model_file.name}: {e}")

        logger.info(f"Startup complete. Cache size: {len(MODEL_CACHE)}")

    except Exception as e:
        logger.error(f"Startup error: {e}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )
