"""Task: compare KNN and Gaussian Naive Bayes on the Iris dataset.

1. Load the Iris dataset.
2. Train KNN and GaussianNB classifiers.
3. Compare the accuracy score of both classifiers and draw a graph.

Concepts: load_iris, train/test split, StandardScaler (KNN needs scaled
features), accuracy_score, matplotlib bar chart.
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # KNN is distance-based, so its features are scaled first.
    knn_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    knn_model.fit(X_train, y_train)
    knn_accuracy = accuracy_score(y_test, knn_model.predict(X_test))

    nb_model = GaussianNB()
    nb_model.fit(X_train, y_train)
    nb_accuracy = accuracy_score(y_test, nb_model.predict(X_test))

    print("KNN Accuracy:", knn_accuracy)
    print("Gaussian Naive Bayes Accuracy:", nb_accuracy)

    # Bar graph comparing both classifiers.
    plt.figure(figsize=(7, 5))
    bars = plt.bar(
        ["KNN", "Gaussian Naive Bayes"],
        [knn_accuracy, nb_accuracy],
        color=["steelblue", "orange"],
    )
    plt.ylim(0, 1.1)
    plt.ylabel("Accuracy")
    plt.title("KNN vs Gaussian Naive Bayes (Iris Dataset)")
    for bar, accuracy in zip(bars, [knn_accuracy, nb_accuracy]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{accuracy:.2%}",
            ha="center",
        )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
