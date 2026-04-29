import shap
import pandas as pd

from ml.predict import load_model
from ml.preprocess import extract_brand


_explainer = None


def get_explainer(model, X_sample):
    global _explainer

    if _explainer is None:
        _explainer = shap.TreeExplainer(model)

    return _explainer


def explain_prediction(data: dict, top_n: int = 5):
    pipeline = load_model()

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    df = pd.DataFrame([data])
    df = extract_brand(df)

    X_transformed = preprocessor.transform(df)

    explainer = get_explainer(model, X_transformed)

    shap_values = explainer.shap_values(X_transformed)

    feature_names = preprocessor.get_feature_names_out()

    shap_dict = dict(zip(feature_names, shap_values[0]))

    # беремо топ фічі по абсолютному впливу
    top_features = dict(
        sorted(
            shap_dict.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:top_n]
    )

    return {
        feature: round(float(value), 2)
        for feature, value in top_features.items()
    }