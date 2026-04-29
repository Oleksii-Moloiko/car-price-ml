from ml.predict import predict


def test_predict_returns_valid_output():
    sample = {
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

    price, confidence = predict(sample)

    assert isinstance(price, float)
    assert isinstance(confidence, float)

    assert price > 0
    assert 0 <= confidence <= 1