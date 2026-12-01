"""HTTP API for churn predictions."""

import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict
from prometheus_client import make_asgi_app
from starlette.responses import JSONResponse

from telecom_churn.config import load_config
from telecom_churn.exception import PredictionInputError
from telecom_churn.logger import configure_logging
from telecom_churn.metrics import (
    HTTP_REQUEST_DURATION,
    HTTP_REQUESTS,
    HTTP_REQUESTS_IN_PROGRESS,
    record_model_loaded,
    record_prediction,
)
from telecom_churn.predict import ModelService
from telecom_churn.schema import CustomerFeatures


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: CustomerFeatures


class PredictResponse(BaseModel):
    churn_prediction: str
    churn_probability: float
    threshold: float
    model_name: str
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    configure_logging(config.log_level)
    model_path: Path = config.training.model_path
    app.state.model_service = ModelService(
        model_path,
        expected_features=CustomerFeatures.model_fields,
    )
    record_model_loaded(
        app.state.model_service.bundle["model_name"],
        app.state.model_service.bundle["model_version"],
    )
    yield


app = FastAPI(
    title="Telecom Churn Prediction API",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/metrics", make_asgi_app())


@app.middleware("http")
async def observe_http_requests(request: Request, call_next):
    """Record request duration and outcome using bounded route labels."""
    if request.url.path == "/metrics" or request.url.path.startswith("/metrics/"):
        token_path = Path(
            os.environ.get(
                "PROMETHEUS_METRICS_TOKEN_FILE",
                "/run/secrets/prometheus_metrics_token",
            )
        )
        try:
            metrics_token = token_path.read_text(encoding="utf-8").strip()
        except OSError:
            metrics_token = ""
        authorization = request.headers.get("authorization", "")
        supplied_token = authorization.removeprefix("Bearer ")
        if not metrics_token:
            return JSONResponse(
                status_code=503,
                content={"detail": "Metrics endpoint authentication is not configured."},
            )
        if not hmac.compare_digest(supplied_token, metrics_token):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        return await call_next(request)

    started = perf_counter()
    HTTP_REQUESTS_IN_PROGRESS.inc()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        duration = perf_counter() - started
        route = request.scope.get("route")
        route_template = getattr(route, "path", "unmatched")
        HTTP_REQUESTS.labels(
            method=request.method,
            route=route_template,
            status_code=str(status_code),
        ).inc()
        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            route=route_template,
        ).observe(duration)
        HTTP_REQUESTS_IN_PROGRESS.dec()


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check for the API process."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    """Readiness check confirming a model is loaded."""
    if not hasattr(app.state, "model_service"):
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "ready"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Return a churn prediction for one customer."""
    service: ModelService = app.state.model_service

    try:
        result = service.predict(request.features.model_dump())
    except PredictionInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    record_prediction(result)
    return PredictResponse(**result)
