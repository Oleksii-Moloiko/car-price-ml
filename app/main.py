from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import logging
import numpy as np
import json

from app.schemas import CarFeatures, PredictionResponse
from app.logging_config import log_event

from ml.predict import predict, load_model
from ml.explain import explain_prediction
from ml.config import MODELS_DIR


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Car Price Prediction API")


@app.get("/")
def root():
    return {"message": "Car Price Prediction API is running"}


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict_price(features: CarFeatures):
    data = features.model_dump()

    logger.info("Received request: %s", data)
    log_event("prediction_request", data)

    price, confidence = predict(data)
    top_features = explain_prediction(data)

    log_event(
        "prediction_response",
        {
            "price": round(price, 2),
            "confidence": round(confidence, 2),
        },
    )

    return PredictionResponse(
        price=price,
        confidence=confidence,
        top_features=top_features,
    )

@app.get("/model-info")
def model_info():
    try:
        with open(MODELS_DIR / "model_metadata.json") as f:
            return json.load(f)
    except Exception:
        return {"error": "metadata not found"}

@app.get("/health")
def health_check():
    try:
        load_model()
        model_loaded = True
    except Exception:
        model_loaded = False

    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_version": "v1",
    }

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log_event(
        "unhandled_error",
        {
            "path": str(request.url.path),
            "error": str(exc),
        },
    )

    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )

