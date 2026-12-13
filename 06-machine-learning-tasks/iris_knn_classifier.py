"""Basic KNN classifier on the Iris dataset.

Concepts: load_iris, train/test split, StandardScaler + KNN in a
Pipeline, accuracy, predicting the species of a new flower.
"""

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # KNN measures distances, so the features are scaled first.
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=3),
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, predictions))

    # Predict a new flower from its four measurements (cm).
    new_flower = [[5.1, 3.5, 1.4, 0.2]]
    prediction = model.predict(new_flower)[0]
    print("Predicted flower:", iris.target_names[prediction])


if __name__ == "__main__":
    main()
