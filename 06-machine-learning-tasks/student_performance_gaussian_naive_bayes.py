"""Student performance prediction with Gaussian Naive Bayes.

Concepts: detecting the target column, train/test split with stratify,
GaussianNB (for numeric features), accuracy, predicting a new student
from values entered by the user.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

DATA_FILE = Path(__file__).parent / "student_performance_nb.csv"
CANDIDATE_TARGETS = ["Performance", "Grade", "Result", "Pass", "Outcome", "Class", "Target"]
SAMPLE_VALUES = "7,85,80,70"  # used when no input is given


def main():
    data = pd.read_csv(DATA_FILE)
    print(data.head())

    # Pick the first known target name present, else the last column.
    target_column = next(
        (col for col in CANDIDATE_TARGETS if col in data.columns),
        data.columns[-1],
    )

    X = data.drop(columns=[target_column, "Student"], errors="ignore")
    X = X.apply(pd.to_numeric, errors="raise")
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=20,
        stratify=y if y.nunique() > 1 else None,
    )

    model = GaussianNB()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, predictions))

    # Predict the class of a new student.
    print("Enter values in this feature order:", ", ".join(X.columns))
    try:
        sample_text = input("Enter sample values separated by commas: ").strip()
    except EOFError:
        sample_text = ""
    if not sample_text:
        sample_text = SAMPLE_VALUES
        print("Using sample values:", sample_text)

    sample_values = sample_text.split(",")
    if len(sample_values) != len(X.columns):
        raise ValueError(f"Please enter exactly {len(X.columns)} values.")

    sample = pd.DataFrame(
        [[float(value.strip()) for value in sample_values]],
        columns=X.columns,
    )
    print("Predicted class:", model.predict(sample)[0])


if __name__ == "__main__":
    main()
