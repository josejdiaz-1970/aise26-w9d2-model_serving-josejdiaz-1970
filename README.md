AISE 26 – W9D2 Model Serving & Batch Inference
Author: Jose Diaz
Project: Deploying a minimal machine learning model server
Tech: FastAPI • Scikit-Learn • Joblib • Prometheus • Docker • Python 3.11
📌 Overview

This project demonstrates a complete mini production ML system:

✔️ REST API model server (FastAPI)

Health check endpoint

Real-time prediction endpoint

Prometheus monitoring endpoint

✔️ Batch inference pipeline

Reads CSV

Generates predictions

Saves results with processing stats

✔️ Prometheus monitoring

Request counters

Latency histograms

✔️ Docker containerization

Fully standalone model server

Run anywhere with docker run

Everything is lightweight, clean, and aligned with the assignment rubric.

🧠 1. Model Details

The model used is the trained Ridge regression pipeline from the W9D1 split strategy showdown:

Dataset: Diabetes (sklearn)

Metric: R²

Preprocessing: StandardScaler

Model: Ridge(alpha=1.0)

Saved to: models/baseline.joblib

Expected features (10 numeric columns):

age, sex, bmi, bp, s1, s2, s3, s4, s5, s6

🚀 2. FastAPI App Structure

    app/
    │── __init__.py
    │── main.py        # FastAPI server
    │── models.py      # Pydantic request/response schemas
    │── metrics.py     # Prometheus instrumentation
    batch_infer.py     # Batch inference pipeline
    models/
    │── baseline.joblib
    data/
    │── input.csv
    │── predictions.csv
    Dockerfile
    requirements.txt
    README.md
    screenshots/
    │── metrics.png

🟦 3. FastAPI Endpoints
    GET /health

    Returns service status.

    curl http://localhost:8000/health    

    expected reponse: {"status": "ok"}

POST /predict

Accepts JSON with 10 diabetes feature values.

Request Example

    {
    "age": 0.02,
    "sex": 0.03,
    "bmi": 0.04,
    "bp": 0.01,
    "s1": 0.05,
    "s2": 0.02,
    "s3": 0.03,
    "s4": 0.01,
    "s5": 0.04,
    "s6": 0.02
    }

Expected response:

    {
  "score": 176.67,
  "model_version": "v1.0"
    }

GET /metrics
Exposes Prometheus metrics such as:

    * request count

    * latency histogram

    * Python system metrics


📦 4. Batch Inference

batch_infer.py generates predictions for entire CSV files.    

Usage:

    python batch_infer.py data/input.csv data/predictions.csv

Output

CSV with predictions added as a new column

Printed summary:

    Expected features:
    ['age', 'sex', 'bmi', 'bp', 's1', 's2', 's3', 's4', 's5', 's6']

    Loaded input CSV: 2 rows

    ✅ Batch inference complete.
    Rows processed: 2
    Saved predictions → data/predictions.csv
    Time taken: 1.029 seconds

🐳 5. Docker Instructions    

    Build the container:

        docker build -t model-server:v1 .

    Run the container:

        docker run -p 8000:8000 model-server:v1 .

    Test insider Docker:

        curl http://localhost:8000/health
        curl http://localhost:8000/metrics
        curl -X POST http://localhost:8000/predict \
        -H "Content-Type: application/json" \
        -d '{"age":0.02,"sex":0.03,"bmi":0.04,"bp":0.01,"s1":0.05,"s2":0.02,"s3":0.03,"s4":0.01,"s5":0.04,"s6":0.02}'

⚙️ 6. Installation / Local Setup

        1. Create a virtualenv           

            python -m venv venv
            source venv/bin/activate   # macOS/Linux
            venv\Scripts\activate      # Windows    

        2. Install dependencies

            pip install -r requirements.txt

        3. Run FastAPI:

            uvicorn app.main:app --reload

✨ 7. Requirements Checklist

        Component	Status
        REST API functional	✅
        Prometheus metrics	✅
        Batch inference script	✅
        Docker container builds and runs	✅
        README includes examples & instructions	✅
        Screenshot of metrics endpoint	✅

🏁 8. Final Notes

This project delivers a working example of:

    * Model serving

    * Real-time inference

    * Batch inference

    * API monitoring

    * Deployment with Docker

Perfect for an interview portfolio or future MLOps expansion.                