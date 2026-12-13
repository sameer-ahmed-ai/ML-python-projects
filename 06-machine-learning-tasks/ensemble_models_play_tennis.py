"""Task 3 (changed dataset): ensemble models on the Play Tennis dataset.

The same five models as the heart-disease version - Decision Tree,
Random Forest, Bagging, AdaBoost and Stacking - trained on the Play
Tennis data, then used to predict three new weather samples.

Concepts: one-hot encoding with pd.get_dummies, LabelEncoder for the
target, ensemble classifiers, aligning new-sample columns with reindex.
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
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

DATA_FILE = Path(__file__).parent / "play_tennis_data.csv"


def main():
    dataset = pd.read_csv(DATA_FILE)

    X = pd.get_dummies(dataset.drop("PlayTennis", axis=1))

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(dataset["PlayTennis"])

    train_X, test_X, train_Y, test_Y = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    base_models = [
        ("decision_tree", DecisionTreeClassifier(random_state=42)),
        ("random_forest", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("adaboost", AdaBoostClassifier(random_state=42)),
    ]

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=50,
            random_state=42,
        ),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "Stacking": StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(max_iter=1000),
            cv=3,
        ),
    }

    for name, classifier in models.items():
        classifier.fit(train_X, train_Y)
        predictions = classifier.predict(test_X)
        print(name, "Accuracy:", accuracy_score(test_Y, predictions))

    # Predict three new weather samples with a tree trained on all data.
    print("\nNEW WEATHER PREDICTION")
    best_model = DecisionTreeClassifier(random_state=42)
    best_model.fit(X, y)

    new_weather = pd.DataFrame(
        [
            ["Sunny", "Cool", "High", "Strong"],
            ["Overcast", "Hot", "Normal", "Weak"],
            ["Rain", "Mild", "High", "Weak"],
        ],
        columns=["Outlook", "Temp", "Humidity", "Wind"],
    )
    new_weather = pd.get_dummies(new_weather).reindex(columns=X.columns, fill_value=0)

    new_predictions = best_model.predict(new_weather)
    for i, prediction in enumerate(new_predictions, start=1):
        print("Weather", i, ":", label_encoder.inverse_transform([prediction])[0])


if __name__ == "__main__":
    main()
