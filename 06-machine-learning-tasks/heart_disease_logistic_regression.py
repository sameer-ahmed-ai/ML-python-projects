"""Task ML 1: heart disease prediction with Logistic Regression.

Concepts: SimpleImputer (filling missing values with the median),
StandardScaler, Pipeline, train/test split, LogisticRegression, accuracy.

Imputing and scaling are done inside a Pipeline fitted on the training
data only, so no information leaks from the test set into training.
"""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).parent / "heart.csv"
TARGET = "output"


def main():
    df = pd.read_csv(DATA_FILE)
    print("Original Dataset:")
    print(df.head())

    X = df.drop(TARGET, axis=1)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Accuracy Score:", accuracy_score(y_test, y_pred))


if __name__ == "__main__":
    main()
