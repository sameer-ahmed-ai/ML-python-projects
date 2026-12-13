"""Task 3: ensemble models on the heart disease dataset.

Compares Decision Tree, Random Forest, Bagging, AdaBoost and Stacking
classifiers by accuracy on the same train/test split.

Concepts: ensemble learning, RandomForestClassifier, BaggingClassifier,
AdaBoostClassifier, StackingClassifier with Logistic Regression as the
final estimator.

Note: this task was practised with two versions of heart.csv whose
target column was named "output" in one and "target" in the other, so
the target column is auto-detected below.
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA_FILE = Path(__file__).parent / "heart.csv"


def main():
    dataset = pd.read_csv(DATA_FILE)

    # Auto-detect the target column ("output" or "target").
    target = "output" if "output" in dataset.columns else "target"
    X = dataset.drop(target, axis=1)
    y = dataset[target]

    train_X, test_X, train_Y, test_Y = train_test_split(
        X, y, random_state=42, test_size=0.3
    )

    dt_model = DecisionTreeClassifier(criterion="gini", random_state=42)
    dt_model.fit(train_X, train_Y)
    print("Decision Tree Accuracy:", accuracy_score(test_Y, dt_model.predict(test_X)))

    rf_model = RandomForestClassifier(n_estimators=100, bootstrap=True, random_state=10)
    rf_model.fit(train_X, train_Y)
    print("Random Forest Accuracy:", accuracy_score(test_Y, rf_model.predict(test_X)))

    bagging_model = BaggingClassifier(
        estimator=DecisionTreeClassifier(criterion="gini"),
        n_estimators=50,
        max_samples=0.9,
        random_state=42,
    )
    bagging_model.fit(train_X, train_Y)
    print("Bagging Accuracy:", accuracy_score(test_Y, bagging_model.predict(test_X)))

    adaboost_model = AdaBoostClassifier(learning_rate=0.01, random_state=42)
    adaboost_model.fit(train_X, train_Y)
    print("AdaBoost Accuracy:", accuracy_score(test_Y, adaboost_model.predict(test_X)))

    # Stacking: base models feed their predictions into a final model.
    base_models = [
        ("decision_tree", DecisionTreeClassifier(random_state=42)),
        ("random_forest", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("adaboost", AdaBoostClassifier(random_state=42)),
    ]
    stacking_model = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
    )
    stacking_model.fit(train_X, train_Y)
    print("Stacking Accuracy:", accuracy_score(test_Y, stacking_model.predict(test_X)))


if __name__ == "__main__":
    main()
