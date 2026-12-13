"""Car selling-price prediction with SGDRegressor and Ordinal Encoding.

Concepts: OrdinalEncoder for text columns (brand, fuel, owner),
StandardScaler for numeric columns, ColumnTransformer, Pipeline,
SGDRegressor (gradient-descent regression, so scaling is essential),
Mean Squared Error, R2 Score, predicting a new car's price.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "cars.csv"
TARGET = "selling_price"


def main():
    data = pd.read_csv(DATA_FILE)
    print("Original Dataset:")
    print(data.head())

    X = data.drop(TARGET, axis=1)
    y = data[TARGET]

    cat_cols = list(X.select_dtypes(include=["object", "category", "str"]).columns)
    num_cols = list(X.select_dtypes(include=["number"]).columns)

    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
            ("num", StandardScaler(), num_cols),
        ]
    )

    # The target (price) is also scaled: SGDRegressor uses gradient
    # descent, which struggles when y values are in the hundreds of
    # thousands. TransformedTargetRegressor scales y for training and
    # converts predictions back to rupees automatically.
    model = TransformedTargetRegressor(
        regressor=Pipeline(
            [
                ("preprocessor", preprocessor),
                ("regressor", SGDRegressor(max_iter=5000, tol=1e-3, random_state=42)),
            ]
        ),
        transformer=StandardScaler(),
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("\nActual Prices:")
    print(y_test.tolist())
    print("\nPredicted Prices:")
    print([round(price) for price in predictions])
    print("\nMean Squared Error:", mean_squared_error(y_test, predictions))
    print("R2 Score:", r2_score(y_test, predictions))

    # Predict the selling price of one new car.
    new_car = pd.DataFrame(
        {
            "brand": ["Maruti"],
            "km_driven": [50000],
            "fuel": ["Petrol"],
            "owner": ["First Owner"],
        }
    )
    print(f"\nNew Car Predicted Price: {model.predict(new_car)[0]:,.0f}")


if __name__ == "__main__":
    main()
