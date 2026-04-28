import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


def extract_brand(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["brand"] = (
        df["CarName"]
        .str.split()
        .str[0]
        .str.lower()
        .replace({
            "vw": "volkswagen",
            "vokswagen": "volkswagen",
            "toyouta": "toyota",
            "porcshce": "porsche",
            "maxda": "mazda",
        })
    )

    premium_brands = [
        "bmw",
        "audi",
        "porsche",
        "jaguar",
        "mercedes-benz",
        "volvo",
    ]

    df["is_premium_brand"] = df["brand"].isin(premium_brands).astype(int)

    return df


def build_preprocessor():
    numeric_features = [
        "symboling",
        "wheelbase",
        "carlength",
        "carwidth",
        "carheight",
        "curbweight",
        "enginesize",
        "boreratio",
        "stroke",
        "compressionratio",
        "horsepower",
        "peakrpm",
        "citympg",
        "highwaympg",
        "is_premium_brand",
    ]

    categorical_features = [
        "fueltype",
        "aspiration",
        "doornumber",
        "carbody",
        "drivewheel",
        "enginelocation",
        "enginetype",
        "cylindernumber",
        "fuelsystem",
        "brand",
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor