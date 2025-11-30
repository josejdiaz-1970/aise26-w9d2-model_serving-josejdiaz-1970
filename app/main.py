# app/main.py

from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import time
import os

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

# ---------------------------------------------------------------------------
# 1. Model + App Setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Diabetes Regression Model Server", version="1.0")

# Resolve absolute path so Docker & local both work
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "diabetes_ridge.joblib")

# Load trained model
model = joblib.load(MODEL_PATH)

MODEL_VERSION = "v1.0"

# ---------------------------------------------------------------------------
# 2. Prometheus Metrics
# ---------------------------------------------------------------------------

# Count requests by endpoint name
api_request_count = Counter(
    "api_request_count",
    "Total number of API requests",
    ["endpoint"]
)

# Measure latency
api_request_latency = Histogram(
    "api_request_latency_seconds",
    "Latency of API requests",
    ["endpoint"]
)

# ---------------------------------------------------------------------------
# 3. Pydantic Model for Prediction Input
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """
    Input schema: must match EXACT diabetes dataset feature names.
    """
    age: float = Field(..., description="Normalized age feature")
    sex: float
    bmi: float
    bp: float
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float
    s6: float


class PredictResponse(BaseModel):
    score: float
    model_version: str


# ---------------------------------------------------------------------------
# 4. Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    api_request_count.labels(endpoint="/health").inc()
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    start = time.time()
    api_request_count.labels(endpoint="/predict").inc()

    # Convert request to model-ready row
    features = [[
        request.age, request.sex, request.bmi, request.bp,
        request.s1, request.s2, request.s3, request.s4,
        request.s5, request.s6
    ]]

    # Run prediction
    prediction = float(model.predict(features)[0])

    # Record latency
    duration = time.time() - start
    api_request_latency.labels(endpoint="/predict").observe(duration)

    return PredictResponse(score=prediction, model_version=MODEL_VERSION)


@app.get("/metrics")
def metrics():
    api_request_count.labels(endpoint="/metrics").inc()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
