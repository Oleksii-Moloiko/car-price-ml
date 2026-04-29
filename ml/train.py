import logging
import joblib
import pandas as pd
import json

from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from ml.config import RAW_DATA_DIR, MODEL_PATH, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE
from ml.preprocess import extract_brand, build_preprocessor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_model():
    data_path = RAW_DATA_DIR / "used_cars.csv"
    logger.info("Loading data from %s", data_path)

    df = pd.read_csv(data_path)
    df = extract_brand(df)

    X = df.drop(columns=[TARGET_COLUMN, "car_ID", "CarName"])
    y = df[TARGET_COLUMN]

    preprocessor = build_preprocessor()

    model = RandomForestRegressor(random_state=RANDOM_STATE)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5],
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    logger.info("Training model...")
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    predictions = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    logger.info("Best params: %s", grid_search.best_params_)
    logger.info("MAE: %.2f", mae)
    logger.info("RMSE: %.2f", rmse)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "model_version": "v1",
        "model_type": "RandomForestRegressor",
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "trained_at": datetime.utcnow().isoformat(),
    }

    metadata_path = MODEL_PATH.parent / "model_metadata.json"

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Model saved to %s", MODEL_PATH)

    return {
        "mae": mae,
        "rmse": rmse,
        "best_params": grid_search.best_params_,
    }


if __name__ == "__main__":
    train_model()