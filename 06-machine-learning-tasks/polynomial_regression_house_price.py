"""Polynomial Regression for house price prediction.

PolynomialFeatures increases the input features (feature engineering):
it adds squared and interaction terms so a Linear Regression model can
fit a curved relationship between house features and price.

Concepts: PolynomialFeatures, StandardScaler, ColumnTransformer,
Pipeline, train/test split, Mean Squared Error and R2 Score.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DATA_FILE = Path(__file__).parent / "house_price_dataset.csv"
NUMERICAL_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathroom",
    "floors",
    "age_years",
    "parking_spaces",
    "location_score",
]
TARGET = "price_pkr"


def main():
    df = pd.read_csv(DATA_FILE)
    X = df[NUMERICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7
    )

    # Polynomial features can become very large, so scale after expanding.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERICAL_FEATURES,
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("Mean Squared Error:", mean_squared_error(y_test, predictions))
    print("R2 Score:", r2_score(y_test, predictions))

    # Predict the price of one new house.
    new_house = pd.DataFrame(
        [
            {
                "area_sqft": 2000,
                "bedrooms": 4,
                "bathroom": 3,
                "floors": 2,
                "age_years": 5,
                "parking_spaces": 1,
                "location_score": 8,
            }
        ],
        columns=NUMERICAL_FEATURES,
    )
    print(f"Predicted house price (PKR): {model.predict(new_house)[0]:,.0f}")


if __name__ == "__main__":
    main()
