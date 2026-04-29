import joblib
import pandas as pd
import numpy as np

from ml.config import MODEL_PATH
from ml.preprocess import extract_brand


_model = None


def load_model():
    global _model

    if _model is None:
        _model = joblib.load(MODEL_PATH)

    return _model


def predict(data: dict):
    pipeline = load_model()

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    df = pd.DataFrame([data])
    df = extract_brand(df)

    X_transformed = preprocessor.transform(df)

    # основний прогноз
    prediction = model.predict(X_transformed)[0]

    # беремо прогнози всіх дерев
    tree_predictions = np.array([
        tree.predict(X_transformed)[0]
        for tree in model.estimators_
    ])

    std = np.std(tree_predictions)

    # переводимо в confidence (евристика)
    confidence = float(np.clip(1 / (1 + std / 1000), 0.5, 0.99))

    return float(prediction), confidence