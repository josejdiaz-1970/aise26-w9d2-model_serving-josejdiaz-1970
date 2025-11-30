# app/models.py

import joblib
from pathlib import Path
from pydantic import BaseModel

MODEL_PATH = Path("models/diabetes_ridge.joblib")

class PredictRequest(BaseModel):
    age: float
    sex: float
    bmi: float
    bp: float
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float
    s6: float

def load_model():
    """Load the persisted trained model (LinearRegression, Ridge, etc)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

model = load_model()
model_version = "v1.0"
