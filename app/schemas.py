from pydantic import BaseModel, Field


class CarFeatures(BaseModel):
    symboling: int

    CarName: str = Field(
        ...,
        json_schema_extra={"example": "bmw x5"}
    )

    fueltype: str
    aspiration: str
    doornumber: str
    carbody: str
    drivewheel: str
    enginelocation: str

    wheelbase: float
    carlength: float
    carwidth: float
    carheight: float
    curbweight: int

    enginetype: str
    cylindernumber: str
    enginesize: int
    fuelsystem: str

    boreratio: float
    stroke: float
    compressionratio: float

    horsepower: int
    peakrpm: int
    citympg: int
    highwaympg: int


class PredictionResponse(BaseModel):
    price: float
    confidence: float
    top_features: dict