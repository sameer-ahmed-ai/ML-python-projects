"""Predict a phone's brand from its specifications using KNN.

Concepts: StandardScaler, OrdinalEncoder (encoding the brand target into
numbers), stratified train/test split, KNeighborsClassifier, accuracy.

Note: scaling is done inside a Pipeline fitted on the training data only.
Scaling the whole dataset before splitting (as in the original practice
code) leaks test-set information into training.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "PhonesData.csv"
FEATURES = ["ram", "storage", "battery", "price"]


def main():
    data = pd.read_csv(DATA_FILE)
    print(data.head())

    # Encode the brand (target) into numbers: e.g. Apple=0, Samsung=1, ...
    encoder = OrdinalEncoder()
    y = encoder.fit_transform(data[["brand"]]).ravel()
    print("Brand classes:", list(encoder.categories_[0]))

    X = data[FEATURES]
    print(X.head())

    # Stratified split keeps the same brand ratio in train and test sets,
    # which is useful for unbalanced data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )
    print(X_train.head())
    print(X_test.head())

    # Scale the features, then classify with KNN.
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, predictions))

    # Predict the brand of one new phone.
    new_phone = pd.DataFrame(
        [{"ram": 8, "storage": 256, "battery": 4500, "price": 90000}],
        columns=FEATURES,
    )
    predicted_brand = encoder.inverse_transform(
        model.predict(new_phone).reshape(-1, 1)
    )[0][0]
    print("Predicted brand for the new phone:", predicted_brand)


if __name__ == "__main__":
    main()
