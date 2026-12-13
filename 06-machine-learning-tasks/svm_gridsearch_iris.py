"""Hyperparameter tuning of an SVM (SVC) with GridSearchCV on Iris.

GridSearchCV tries every combination of the given parameters (C and
kernel) with 5-fold cross-validation and keeps the best one.

Concepts: load_iris, train/test split, SVC, GridSearchCV, best_params_,
best_score_, best_estimator_, training vs test accuracy.
"""

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC


def main():
    X, y = load_iris(return_X_y=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = SVC()
    param_grid = {
        "C": [0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 3, 4, 5],
        "kernel": ["rbf", "sigmoid", "linear"],
    }

    grid_search = GridSearchCV(model, param_grid, cv=5)
    grid_search.fit(X_train, y_train)

    print("Best parameters:", grid_search.best_params_)
    print("Best cross-validation score:", grid_search.best_score_)

    best_model = grid_search.best_estimator_

    train_accuracy = accuracy_score(y_train, best_model.predict(X_train))
    print("Training accuracy:", train_accuracy)

    test_accuracy = accuracy_score(y_test, best_model.predict(X_test))
    print("Test Accuracy:", test_accuracy)


if __name__ == "__main__":
    main()
