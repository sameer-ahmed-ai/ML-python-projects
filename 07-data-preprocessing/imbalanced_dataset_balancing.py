"""Handling an imbalanced classification dataset (Task 2).

Concepts: class distribution, undersampling, oversampling and SMOTE,
then comparing Logistic Regression performance on the original,
undersampled, oversampled and SMOTE-balanced training data using
accuracy, precision, recall, F1-score and the confusion matrix.

Dataset: credit_risk_dataset.csv (small sample dataset included beside
this script; the original CSV was not provided). Target: loan_status.

Requires: imbalanced-learn (pip install imbalanced-learn)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "credit_risk_dataset.csv"
TARGET = "loan_status"


def plot_class_distribution(class_counts: pd.Series, encoder: LabelEncoder) -> None:
    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        [str(encoder.classes_[i]) for i in class_counts.index],
        class_counts.values,
    )
    plt.title("Original Class Distribution", fontsize=15)
    plt.xlabel("Loan Status Classes", fontsize=12)
    plt.ylabel("Number of Samples", fontsize=12)

    total = class_counts.sum()
    for bar, count in zip(bars, class_counts.values):
        percentage = (count / total) * 100
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count}\n({percentage:.2f}%)",
            ha="center",
            va="bottom",
        )

    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


def main() -> None:
    data = pd.read_csv(DATA_FILE)
    data = data.dropna(subset=[TARGET])

    X = data.drop(TARGET, axis=1)
    y = data[TARGET]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    num_cols = X.select_dtypes(include=["number"]).columns
    cat_cols = X.select_dtypes(include=["object", "category", "str"]).columns

    print("Original Dataset Shape:", X.shape)
    print("\nClass Distribution:")
    class_counts = pd.Series(y).value_counts().sort_index()
    for i, count in class_counts.items():
        print(f"{encoder.classes_[i]}: {count}")

    plot_class_distribution(class_counts, encoder)

    # Split first, then balance only the training data (no data leakage).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ]
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    # Three balancing techniques applied to the training data.
    X_under, y_under = RandomUnderSampler(random_state=42).fit_resample(
        X_train, y_train
    )
    X_over, y_over = RandomOverSampler(random_state=42).fit_resample(
        X_train, y_train
    )
    X_smote, y_smote = SMOTE(random_state=42).fit_resample(X_train, y_train)

    datasets = {
        "Original Dataset": (X_train, y_train),
        "Undersampling": (X_under, y_under),
        "Oversampling": (X_over, y_over),
        "SMOTE": (X_smote, y_smote),
    }

    results = []
    for name, (X_data, y_data) in datasets.items():
        model = LogisticRegression(max_iter=5000)
        model.fit(X_data, y_data)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)

        results.append(
            {
                "Technique": name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
            }
        )

        print("\nModel:", name)
        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))

    print("\nFinal Model Comparison:")
    print(pd.DataFrame(results).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
