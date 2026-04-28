from fastapi import FastAPI
import logging
import numpy as np

from app.schemas import CarFeatures, PredictionResponse
from ml.predict import predict


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Car Price Prediction API")


@app.get("/")
def root():
    return {"message": "Car Price Prediction API is running"}


@app.post("/predict", response_model=PredictionResponse)
def predict_price(features: CarFeatures):
    data = features.dict()

    logger.info("Received request: %s", data)

    price = predict(data)

    # fake confidence (потім замінимо на нормальний)
    confidence = float(np.clip(1 - (price / 100000), 0.5, 0.95))

    return PredictionResponse(
        price=price,
        confidence=confidence,
    )