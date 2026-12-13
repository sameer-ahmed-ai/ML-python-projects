"""Handling missing values and categorical data + Logistic Regression.

Concepts: SimpleImputer (mean for numeric, most frequent for categorical),
OneHotEncoder, ColumnTransformer, Pipeline, LogisticRegression,
accuracy score. The target is Pass (1) when Marks > 50, otherwise Fail (0).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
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

    # Convert marks into a Pass/Fail classification target.
    data["Result"] = (data["Marks"] > 50).astype(int)

    X = data.drop(["Marks", "Result"], axis=1)
    y = data["Result"]

    num_cols = ["StudyHours", "Attendance"]
    cat_cols = ["City"]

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
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\nActual Results:", list(y_test))
    print("Predicted Results:", y_pred)

    print("\nAccuracy Score:", accuracy_score(y_test, y_pred))

    new_student = pd.DataFrame(
        {"StudyHours": [6], "Attendance": [85], "City": ["Lahore"]}
    )
    prediction = model.predict(new_student)
    print("\nPredicted Student Result:", "Pass" if prediction[0] == 1 else "Fail")


if __name__ == "__main__":
    main()
