"""Prometheus metrics for API health and aggregate prediction behavior."""

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "telecom_churn_http_requests_total",
    "HTTP requests handled by the churn API.",
    ("method", "route", "status_code"),
)
HTTP_REQUEST_DURATION = Histogram(
    "telecom_churn_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ("method", "route"),
)
HTTP_REQUESTS_IN_PROGRESS = Gauge(
    "telecom_churn_http_requests_in_progress",
    "Number of HTTP requests currently being handled.",
)
PREDICTIONS = Counter(
    "telecom_churn_predictions_total",
    "Successful churn predictions by model and predicted class.",
    ("model_name", "prediction"),
)
PREDICTION_PROBABILITY = Histogram(
    "telecom_churn_prediction_probability",
    "Predicted churn probability distribution.",
    ("model_name",),
    buckets=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)
MODEL_INFO = Gauge(
    "telecom_churn_model_info",
    "Information about a model loaded by the API; value is always one.",
    ("model_name", "model_version"),
)


def record_model_loaded(model_name: str, model_version: str) -> None:
    """Expose the model currently loaded by this API process."""
    MODEL_INFO.labels(model_name=model_name, model_version=model_version).set(1)


def record_prediction(result: dict[str, object]) -> None:
    """Record aggregate prediction metrics without customer-level feature data."""
    model_name = str(result["model_name"])
    prediction = str(result["churn_prediction"])
    probability = float(result["churn_probability"])

    PREDICTIONS.labels(model_name=model_name, prediction=prediction).inc()
    PREDICTION_PROBABILITY.labels(model_name=model_name).observe(probability)
