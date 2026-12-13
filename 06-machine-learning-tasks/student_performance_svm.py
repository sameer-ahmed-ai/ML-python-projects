"""Task 1: student performance prediction with a Support Vector Classifier.

Concepts: ColumnTransformer (scaling numeric columns and one-hot encoding
categorical columns in one step), Pipeline, SVC, predicting a new student
from values entered column by column.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

DATA_FILE = Path(__file__).parent / "student_performance_svm.csv"


def ask(prompt, default):
    """Read input, falling back to a sample value when there is none."""
    try:
        value = input(prompt).strip()
    except EOFError:
        return default
    return value or default


def main():
    df = pd.read_csv(DATA_FILE)

    # The last column is the target; everything else is a feature.
    target = df.columns[-1]
    X = df.drop(target, axis=1)
    y = df[target]

    num_cols = list(X.select_dtypes(include="number").columns)
    cat_cols = list(X.select_dtypes(exclude="number").columns)

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = Pipeline(
        [
            ("preprocess", preprocessor),
            ("svc", SVC()),
        ]
    )
    model.fit(X, y)

    # Ask for one new student's values (sample defaults: first data row).
    sample = {}
    for col in X.columns:
        default = str(X.iloc[0][col])
        value = ask(f"Enter {col}: ", default)
        sample[col] = float(value) if col in num_cols else value

    sample_df = pd.DataFrame([sample])
    prediction = model.predict(sample_df)
    print("Predicted output:", prediction[0])


if __name__ == "__main__":
    main()
