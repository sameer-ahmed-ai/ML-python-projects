"""Predict a phone's price from its specifications using KNN.

Price is a continuous numeric value, so this is a regression problem:
KNeighborsRegressor is used instead of KNeighborsClassifier (a classifier
would treat every distinct price as a separate class). The model predicts
the average price of the k most similar phones.

Concepts: train/test split, StandardScaler + KNN in a Pipeline, R2 score,
predicting the price of a new phone.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).parent / "Phones.csv"
TARGET = "Price"


def main():
    data = pd.read_csv(DATA_FILE)
    print(data.head())

    X = data.drop(TARGET, axis=1)
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=3),
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("R2 Score:", r2_score(y_test, predictions))

    # New phone: RAM=6 GB, Storage=128 GB, Camera=8 MP, Battery=5000 mAh.
    new_phone = pd.DataFrame(
        [{"RAM": 6, "Storage": 128, "Camera": 8, "Battery": 5000}],
        columns=X.columns,
    )
    print(f"Predicted Price: {model.predict(new_phone)[0]:,.0f}")


if __name__ == "__main__":
    main()
