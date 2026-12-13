"""Handling missing values and categorical data + Linear Regression.

Concepts: SimpleImputer (mean for numeric, most frequent for categorical),
OneHotEncoder, ColumnTransformer, Pipeline, LinearRegression,
mean squared error and R2 score.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def main() -> None:
    data = pd.DataFrame(
        {
            "StudyHours": [2, 3, 4, None, 5, 6, 7, 8, 4, 9, 5, 10],
            "Attendance": [50, 60, 65, 70, None, 80, 85, 90, 75, 95, 80, 98],
            "City": [
                "Lahore", "Karachi", "Lahore", "Islamabad", None, "Karachi",
                "Lahore", "Islamabad", "Karachi", "Lahore", "Islamabad", "Karachi",
            ],
            "Marks": [40, 45, 50, 55, 60, 65, 70, 80, 58, 85, 68, 95],
        }
    )

    print("Original Dataset:")
    print(data)

    print("\nMissing Values:")
    print(data.isnull().sum())

    X = data.drop("Marks", axis=1)
    y = data["Marks"]

    num_cols = ["StudyHours", "Attendance"]
    cat_cols = ["City"]

    # Numeric: fill missing with the mean.
    # Categorical: fill missing with the most frequent value, then one-hot encode.
    preprocessor = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="mean"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\nActual Marks:", list(y_test))
    print("Predicted Marks:", y_pred.round(2))

    print("\nMean Squared Error:", round(mean_squared_error(y_test, y_pred), 2))
    print("R2 Score:", round(r2_score(y_test, y_pred), 3))

    new_student = pd.DataFrame(
        {"StudyHours": [6], "Attendance": [85], "City": ["Lahore"]}
    )
    prediction = model.predict(new_student)
    print("\nPredicted Student Marks:", round(prediction[0], 2))


if __name__ == "__main__":
    main()
