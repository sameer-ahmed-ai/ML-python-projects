"""Question 2: Naive Bayes Classification - scholarship category.

Gaussian Naive Bayes predicts a scholarship category for a new student
and prints the probability of each category.

Dataset: naive_bayes_scholarship_dataset.csv (sample data in this folder)
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

DATA_FILE = Path(__file__).parent / "naive_bayes_scholarship_dataset.csv"
FEATURES = ["CGPA", "Attendance", "FamilyIncome_Thousands"]


def main():
    df = pd.read_csv(DATA_FILE)

    X = df[FEATURES]
    y = df["Category"]

    # Drop rows with missing feature values.
    valid_data = X.notna().all(axis=1)
    X = X[valid_data]
    y = y[valid_data]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = GaussianNB()
    model.fit(X_train, y_train)
    print("Test accuracy:", round(model.score(X_test, y_test), 4))

    new_student = pd.DataFrame([[3.3, 86, 42]], columns=FEATURES)

    print("Predicted Category:", model.predict(new_student)[0])
    print("Probabilities:", model.predict_proba(new_student)[0].round(4))
    print("Categories:", model.classes_)


if __name__ == "__main__":
    main()
