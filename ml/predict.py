import joblib
import pandas as pd

from ml.config import MODEL_PATH
from ml.preprocess import extract_brand


_model = None


def load_model():
    global _model

    if _model is None:
        _model = joblib.load(MODEL_PATH)

    return _model


def predict(data: dict) -> float:
    model = load_model()

    df = pd.DataFrame([data])
    df = extract_brand(df)

    prediction = model.predict(df)[0]

    return float(prediction)