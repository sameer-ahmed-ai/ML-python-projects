"""5-fold cross-validation of a KNN classifier on the Iris dataset.

Problem statement: develop a machine learning classification model using
the Iris dataset and evaluate its performance using 5-fold cross
validation. Calculate and display the accuracy of each fold and the
average accuracy of the model.

Tasks:
- Load the Iris dataset using scikit-learn.
- Separate the input features (X) and target label (y).
- Create a KFold cross-validation object with 5 splits.
- Display the accuracy of each fold and calculate the average accuracy.
- Explain why k-fold cross-validation is useful.

Concepts: KFold, KNeighborsClassifier, accuracy_score.
"""

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier


def main():
    iris = load_iris()
    X = iris.data
    y = iris.target

    # 5 splits, shuffled so each fold gets a mix of all classes.
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    model = KNeighborsClassifier()

    accuracies = []
    for fold, (train_index, test_index) in enumerate(kf.split(X), start=1):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))
        accuracies.append(accuracy)
        print(f"Fold {fold} Accuracy:", accuracy)

    average_accuracy = sum(accuracies) / len(accuracies)
    print("Average Accuracy:", average_accuracy)

    print(
        "\nWhy k-fold cross-validation is useful:\n"
        "- Every sample is used for both training and testing (in different\n"
        "  folds), so no data is wasted.\n"
        "- The average of the fold accuracies is a more reliable estimate of\n"
        "  model performance than a single train/test split, which can be\n"
        "  lucky or unlucky depending on which samples land in the test set.\n"
        "- It shows how stable the model is: similar fold accuracies mean the\n"
        "  model generalises consistently."
    )


if __name__ == "__main__":
    main()
