from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_predict_endpoint():
    payload = {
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

    response = client.post("/api/v1/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert "price" in data
    assert "confidence" in data
    assert "top_features" in data

    assert isinstance(data["price"], float)
    assert isinstance(data["confidence"], float)
    assert isinstance(data["top_features"], dict)