"""Question 1: K-Nearest Neighbors (KNN) - loan risk prediction.

Predicts the risk category for a new applicant with K=3, compares the
result with scaled features, then tests K = 1, 3, 5, 7 on a
train/test split.

Dataset: knn_loan_risk_dataset.csv (sample data included in this folder)
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).parent / "knn_loan_risk_dataset.csv"


def main():
    df = pd.read_csv(DATA_FILE)

    X = df[["AnnualIncome_Thousands", "ExistingDebt_Thousands"]]
    y = df["Risk"]

    print(df.head())

    # Drop rows with missing feature values.
    valid_data = X.notna().all(axis=1)
    X = X[valid_data]
    y = y[valid_data]

    new_applicant = pd.DataFrame(
        [[43, 14]], columns=["AnnualIncome_Thousands", "ExistingDebt_Thousands"]
    )

    # K=3 prediction on the original (unscaled) features.
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X, y)
    print("K=3 Prediction:", model.predict(new_applicant)[0])

    # Same prediction after scaling the features.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    new_applicant_scaled = scaler.transform(new_applicant)

    scaled_model = KNeighborsClassifier(n_neighbors=3)
    scaled_model.fit(X_scaled, y)
    print("Scaled K=3 Prediction:", scaled_model.predict(new_applicant_scaled)[0])

    # Compare different K values on a train/test split.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    for k in [1, 3, 5, 7]:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, knn.predict(X_test))
        print("K =", k, "Accuracy =", round(accuracy, 4))


if __name__ == "__main__":
    main()
