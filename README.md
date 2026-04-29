# 🚗 Car Price Prediction API

Production-ready Machine Learning service for predicting used car prices based on vehicle characteristics.

---

## 🧠 Problem

Estimating the price of a used car is complex and depends on many factors such as engine size, brand, fuel type, and technical specifications.

Manual estimation is:

* subjective
* inconsistent
* not scalable

---

## 💡 Solution

This project provides a **production-ready ML API** that:

* predicts car price
* returns model confidence
* explains predictions using SHAP

---

## ⚙️ Tech Stack

* Python 3.11
* pandas, numpy
* scikit-learn
* FastAPI
* SHAP (Explainability)
* pytest (Testing)
* Docker

---

## 🏗️ Architecture

```
car-price-ml/
│
├── app/            # FastAPI application
├── ml/             # ML pipeline (train, predict, preprocess)
├── data/           # datasets (not tracked in git)
├── models/         # trained models
├── tests/          # unit + API tests
│
├── Dockerfile
├── requirements.txt
├── README.md
```

---

## 🔁 ML Pipeline

* Feature engineering:

  * brand extraction from CarName
  * premium brand flag
* Preprocessing:

  * numerical scaling
  * categorical encoding (OneHot)
* Model:

  * RandomForestRegressor
* Hyperparameter tuning:

  * GridSearchCV
* Metrics:

  * MAE ≈ 1315$
  * RMSE ≈ 1874$

---

## 🔍 Explainability

The API uses **SHAP** to explain predictions.

Example:

```json
"top_features": {
  "num__curbweight": -4454.03,
  "num__enginesize": -2006.35,
  "num__highwaympg": 1124.14
}
```

---

## 📊 Confidence Score

Confidence is calculated based on **variance of predictions across trees** in Random Forest.

* low variance → high confidence
* high variance → low confidence

---

## 🚀 How to Run Locally

### 1. Clone repo

```bash
git clone https://github.com/yourname/car-price-ml.git
cd car-price-ml
```

### 2. Create virtual env

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train model

```bash
python -m ml.train
```

### 5. Run API

```bash
python -m uvicorn app.main:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

---

## 🐳 Run with Docker

```bash
docker build -t car-price-api .
docker run -p 8000:8000 car-price-api
```

---

## 📡 API Example

### POST `/predict`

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

### Response

```json
{
  "price": 15640.09,
  "confidence": 0.78,
  "top_features": {
    "num__curbweight": -4454.03,
    "num__enginesize": -2006.35,
    "num__highwaympg": 1124.14
  }
}
```

---

## 🧪 Tests

Run:

```bash
python -m pytest -v
```

Includes:

* unit tests for ML logic
* API endpoint tests

---

## 📦 Deployment

You can deploy this service using:

* Render
* Railway
* Docker-based cloud platforms

---

## 🔥 Key Features

* Production-ready ML pipeline
* Clean architecture
* Explainable AI (SHAP)
* Confidence estimation
* Fully tested API
* Dockerized

---

## 👨‍💻 Author

Oleksii Moloiko

---
