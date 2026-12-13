"""Gaussian Naive Bayes on a tiny hand-made dataset.

Concepts: building a DataFrame from a dictionary, separating features
and label, train/test split, GaussianNB, accuracy.
"""

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def main():
    data = {
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [5, 4, 3, 2, 1],
        "label": ["A", "B", "A", "B", "A"],
    }
    df = pd.DataFrame(data)
    print(df.head())

    X = df[["feature1", "feature2"]]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Create and train the model.
    model = GaussianNB()
    model.fit(X_train, y_train)

    # Make predictions and calculate accuracy.
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))


if __name__ == "__main__":
    main()
