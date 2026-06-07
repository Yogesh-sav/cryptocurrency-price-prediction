"""
Prometheus metrics exporter for FastAPI.
Provides /metrics endpoint for Prometheus scraping with model prediction and API performance metrics.
"""

import logging
import time
from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry
from fastapi import Request

logger = logging.getLogger(__name__)

# Create a custom registry for app metrics
REGISTRY = CollectorRegistry()

# Define metrics
predictions_total = Counter(
    'predictions_total',
    'Total number of predictions made',
    ['model_type', 'coin_symbol', 'status'],
    registry=REGISTRY
)

prediction_latency_seconds = Histogram(
    'prediction_latency_seconds',
    'Prediction latency in seconds',
    ['model_type', 'coin_symbol'],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
    registry=REGISTRY
)

active_requests = Gauge(
    'active_requests',
    'Number of active requests',
    registry=REGISTRY
)

prediction_errors_total = Counter(
    'prediction_errors_total',
    'Total prediction errors',
    ['error_type', 'coin_symbol'],
    registry=REGISTRY
)

model_cache_hits_total = Counter(
    'model_cache_hits_total',
    'Model cache hits',
    ['model_type', 'coin_symbol'],
    registry=REGISTRY
)

model_cache_misses_total = Counter(
    'model_cache_misses_total',
    'Model cache misses',
    ['model_type', 'coin_symbol'],
    registry=REGISTRY
)

model_load_failures_total = Counter(
    'model_load_failures_total',
    'Model loading failures',
    ['model_type', 'coin_symbol'],
    registry=REGISTRY
)

api_requests_total = Counter(
    'api_requests_total',
    'Total API requests',
    ['method', 'endpoint', 'status_code'],
    registry=REGISTRY
)

api_request_latency_seconds = Histogram(
    'api_request_latency_seconds',
    'API request latency in seconds',
    ['method', 'endpoint'],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0),
    registry=REGISTRY
)

models_loaded = Gauge(
    'models_loaded_total',
    'Total models currently loaded in cache',
    registry=REGISTRY
)

data_completeness = Gauge(
    'data_completeness_percent',
    'Data completeness percentage',
    registry=REGISTRY
)

data_freshness_hours = Gauge(
    'data_freshness_hours',
    'Hours since last data update',
    registry=REGISTRY
)


async def metrics_middleware(request: Request, call_next):
    """
    Middleware to track API request metrics.
    Records latency, errors, and endpoint statistics.
    """
    # Extract endpoint info
    method = request.method
    path = request.url.path

    # Normalize path for labels (avoid high cardinality)
    if path.startswith('/predict'):
        endpoint = '/predict'
    elif path.startswith('/health'):
        endpoint = '/health'
    elif path.startswith('/coins'):
        endpoint = '/coins'
    elif path.startswith('/models'):
        endpoint = '/models'
    else:
        endpoint = 'other'

    # Track active requests
    active_requests.inc()
    start_time = time.time()

    try:
        response = await call_next(request)

        # Record metrics
        duration = time.time() - start_time
        api_request_latency_seconds.labels(method=method, endpoint=endpoint).observe(duration)
        api_requests_total.labels(
            method=method,
            endpoint=endpoint,
            status_code=response.status_code
        ).inc()

        return response

    except Exception as e:
        duration = time.time() - start_time
        api_request_latency_seconds.labels(method=method, endpoint=endpoint).observe(duration)

        # Record error
        error_type = type(e).__name__
        api_requests_total.labels(
            method=method,
            endpoint=endpoint,
            status_code=500
        ).inc()

        logger.error(f"Request error: {error_type} for {method} {path}")
        raise

    finally:
        active_requests.dec()


def record_prediction(model_type: str, coin_symbol: str, status: str, latency: float):
    """Record prediction metrics."""
    predictions_total.labels(
        model_type=model_type,
        coin_symbol=coin_symbol,
        status=status
    ).inc()

    prediction_latency_seconds.labels(
        model_type=model_type,
        coin_symbol=coin_symbol
    ).observe(latency)


def record_prediction_error(error_type: str, coin_symbol: str):
    """Record prediction error."""
    prediction_errors_total.labels(
        error_type=error_type,
        coin_symbol=coin_symbol
    ).inc()


def record_model_cache_hit(model_type: str, coin_symbol: str):
    """Record model cache hit."""
    model_cache_hits_total.labels(
        model_type=model_type,
        coin_symbol=coin_symbol
    ).inc()


def record_model_cache_miss(model_type: str, coin_symbol: str):
    """Record model cache miss."""
    model_cache_misses_total.labels(
        model_type=model_type,
        coin_symbol=coin_symbol
    ).inc()


def record_model_load_failure(model_type: str, coin_symbol: str):
    """Record model loading failure."""
    model_load_failures_total.labels(
        model_type=model_type,
        coin_symbol=coin_symbol
    ).inc()


def set_models_loaded(count: int):
    """Set total models loaded."""
    models_loaded.set(count)


def set_data_completeness(percentage: float):
    """Set data completeness percentage."""
    data_completeness.set(percentage)


def set_data_freshness(hours: float):
    """Set data freshness in hours."""
    data_freshness_hours.set(hours)
