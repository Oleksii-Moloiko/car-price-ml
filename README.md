# 🚗 Car Price Prediction API

Production-ready Machine Learning API for predicting used car prices based on vehicle technical characteristics.

The project demonstrates the full lifecycle of an ML-powered backend service: data preprocessing, model training, prediction API, explainability, confidence estimation, testing, Dockerization, and CI/CD.

---

## 📌 Project Overview

This service accepts car features as input and returns:

- predicted car price
- confidence score
- SHAP-based explanation of the most influential features

The goal of this project is not only to train a model, but to build a production-like ML system with clean architecture, tests, Docker support, and automated CI checks.

---

## 🧠 Problem

Used car price estimation depends on multiple technical and categorical factors such as:

- brand
- engine size
- horsepower
- fuel type
- car body
- drive wheel
- dimensions
- curb weight
- mileage-related efficiency indicators

Manual price estimation can be subjective and inconsistent.

This project solves the problem by exposing a trained Machine Learning model through a REST API.

---

## 💡 Solution

The project provides a FastAPI-based service that:

1. Receives structured car data
2. Validates input using Pydantic
3. Applies the same preprocessing pipeline used during training
4. Predicts the estimated car price
5. Calculates prediction confidence
6. Returns SHAP-based feature explanations

---

## ⚙️ Tech Stack

- Python 3.11
- pandas
- numpy
- scikit-learn
- FastAPI
- Pydantic
- SHAP
- joblib
- pytest
- Docker
- GitHub Actions

---

## 🏗️ Project Structure

```text
car-price-ml/
│
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app and API endpoints
│   ├── schemas.py           # Pydantic request/response schemas
│   ├── model_loader.py      # Model loading helpers
│   └── logging_config.py    # Structured logging
│
├── ml/
│   ├── __init__.py
│   ├── config.py            # Project paths and constants
│   ├── preprocess.py        # Feature engineering and preprocessing pipeline
│   ├── train.py             # Model training and metadata generation
│   ├── predict.py           # Prediction logic
│   └── explain.py           # SHAP explainability logic
│
├── data/
│   ├── raw/
│   │   └── used_cars.csv    # Training dataset
│   └── processed/
│
├── models/
│   ├── model_v1.pkl         # Trained model artifact
│   └── model_metadata.json  # Model metrics and version metadata
│
├── notebooks/
│   └── notebook.ipynb       # EDA / experimentation
│
├── tests/
│   ├── test_api.py          # API endpoint tests
│   └── test_predict.py      # ML prediction tests
│
├── .github/
│   └── workflows/
│       └── tests.yml        # GitHub Actions CI workflow
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── Makefile
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

The project uses a used cars dataset with technical vehicle characteristics.

### Main features include:

- CarName
- fueltype
- aspiration
- doornumber
- carbody
- drivewheel
- enginelocation
- wheelbase
- carlength
- carwidth
- carheight
- curbweight
- enginetype
- cylindernumber
- enginesize
- fuelsystem
- boreratio
- stroke
- compressionratio
- horsepower
- peakrpm
- citympg
- highwaympg

### Target column:
```
price
```

---

## 🔁 Machine Learning Pipeline

The ML pipeline is built using sklearn.pipeline.Pipeline and ColumnTransformer.

### Feature Engineering

The project includes custom feature engineering:

- Extracts car brand from CarName
- Fixes inconsistent brand names
- Creates is_premium_brand feature

Example premium brands:
```
bmw, audi, porsche, jaguar, mercedes-benz, volvo
```

### Preprocessing

Numerical features:

- missing values filled with median
- scaled using StandardScaler

Categorical features:

- missing values filled with most frequent value
- encoded using OneHotEncoder

### Model

The model used:
```
RandomForestRegressor
```

### Hyperparameter Tuning

The model is tuned using:
```
GridSearchCV
```
Example tuned parameters:

- n_estimators
- max_depth
- min_samples_split

---

## 📈 Model Metrics

Current model performance:
```
MAE: 1315.66
RMSE: 1874.47
```

Interpretation:

- On average, the model prediction differs from the actual car price by around 1315 monetary units.
- RMSE is higher because it penalizes larger prediction errors more strongly

---

## 🔍 Explainability

The API uses SHAP to explain predictions.

For every prediction, the service returns the most important features that influenced the result.

Example response:
```json
{
  "top_features": {
    "num__curbweight": -4454.03,
    "num__enginesize": -2006.35,
    "num__highwaympg": 1124.14,
    "num__is_premium_brand": 1042.73,
    "num__horsepower": -594.71
  }
}
```
Positive values increase the predicted price.
Negative values decrease the predicted price.

---

## 📊 Confidence Score

Confidence is calculated using the variance of predictions across individual trees in the Random Forest model.

Logic:

- if trees produce similar predictions → higher confidence
- if trees produce very different predictions → lower confidence

This gives a more meaningful confidence score than a hardcoded or random value.

---

## 🌐 API Endpoints
### Root
```http
GET /
```
Response:
```json
{
  "message": "Car Price Prediction API is running"
}
```

---

### Health Check
```http
GET /health
```
Response:
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "v1"
}
```

---

### Model Info
```http
GET /model-info
```
Response:
```json
{
  "model_version": "v1",
  "model_type": "RandomForestRegressor",
  "mae": 1315.66,
  "rmse": 1874.47,
  "trained_at": "2026-05-12T10:30:00"
}
```

---

### Predict Car Price
```http
POST /api/v1/predict
```
Request body:
```json
{
  "symboling": 3,
  "CarName": "bmw x5",
  "fueltype": "gas",
  "aspiration": "std",
  "doornumber": "four",
  "carbody": "sedan",
  "drivewheel": "rwd",
  "enginelocation": "front",
  "wheelbase": 100,
  "carlength": 176,
  "carwidth": 66,
  "carheight": 54,
  "curbweight": 2500,
  "enginetype": "ohc",
  "cylindernumber": "four",
  "enginesize": 130,
  "fuelsystem": "mpfi",
  "boreratio": 3.5,
  "stroke": 3.0,
  "compressionratio": 9.0,
  "horsepower": 120,
  "peakrpm": 5000,
  "citympg": 22,
  "highwaympg": 28
}
```
Response:
```json
{
  "price": 15640.09,
  "confidence": 0.78,
  "top_features": {
    "num__is_premium_brand": 1653.24,
    "num__enginesize": -1444.67,
    "num__highwaympg": 744.44,
    "num__horsepower": 432.51,
    "cat__brand_bmw": 408.65
  }
}
```

---

## 🚀 How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Oleksii-Moloiko/car-price-ml.git
cd car-price-ml
```

### 2. Create virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python -m ml.train
```

Or using Makefile:

```bash
make train
```

### 5. Run the API

```bash
python -m uvicorn app.main:app --reload
```

Or:

```bash
make run
```

Open Swagger documentation:

```
http://127.0.0.1:8000/docs
```

---

## 🧪 Running Tests

Run all tests:

```bash
python -m pytest -v
```

Or using Makefile:

```bash
make test
```

Current test coverage includes:

- prediction logic test
- API endpoint test

---

## 🐳 Docker
### Build Docker image

```bash
docker build -t car-price-api .
```

Or:

```bash
make docker-build
```

### Run Docker container

```bash
docker run -p 8000:8000 car-price-api
```

Or:

```bash
make docker-run
```

Open:

```
http://localhost:8000/docs
```

---

## 🔄 CI/CD

The project uses GitHub Actions to automatically run tests on:

- push to main
- pull request to main

CI workflow steps:

1. Checkout repository
2. Set up Python 3.11
3. Install dependencies
4. Train model
5. Run tests

Workflow file:

```bash
.github/workflows/tests.yml
```

---

## 📝 Makefile Commands

```bash
make train
```

Train the model.

```bash
make run
```

Run the FastAPI server locally.

```bash
make test
```

Run tests.

```bash
make docker-build
```

Build Docker image.

```bash
make docker-run
```

Run Docker container.

---

## 🪵 Logging

The project uses structured JSON logging for production-style observability.

Example log:

```json
{
  "event": "prediction_request",
  "data": {
    "CarName": "bmw x5",
    "horsepower": 120,
    "enginesize": 130
  }
}
```

Prediction response logs include:

```json
{
  "event": "prediction_response",
  "data": {
    "price": 15640.09,
    "confidence": 0.78
  }
}
```

---

## 🛡️ Error Handling

The API includes a global error handler that returns a consistent response for unexpected errors.

Example:

```json
{
  "detail": "Internal server error"
}
```

Unhandled errors are logged with request path and error details.

---

## 📦 Model Metadata

After training, the project generates model metadata:

```json
{
  "model_version": "v1",
  "model_type": "RandomForestRegressor",
  "mae": 1315.66,
  "rmse": 1874.47,
  "trained_at": "2026-05-12T10:30:00"
}
```

This metadata is available through:

```http
GET /model-info
```

---

## ✅ Key Features

- End-to-end ML pipeline
- Clean project architecture
- Feature engineering
- Hyperparameter tuning
- FastAPI prediction service
- Pydantic validation
- SHAP explainability
- Confidence estimation
- Model metadata tracking
- Health check endpoint
- Structured logging
- Global error handling
- Unit and API tests
- Docker support
- GitHub Actions CI

---

## 🔮 Future Improvements

Potential next steps:

- Add batch prediction endpoint
- Add feature importance endpoint
- Add model registry structure
- Add API authentication
- Add monitoring metrics endpoint
- Add data drift detection
- Deploy to Render, Railway, or another cloud platform
- Add frontend demo page
- Improve model with more advanced algorithms such as XGBoost or LightGBM

---

## 👨‍💻 Author

Oleksii Moloiko