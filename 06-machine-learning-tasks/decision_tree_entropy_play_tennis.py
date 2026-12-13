"""Task 2: Decision Tree (entropy) on the Play Tennis dataset.

Concepts: LabelEncoder (one encoder per column, kept in a dictionary so
predictions can be converted back to text), DecisionTreeClassifier with
criterion="entropy", predicting new weather samples, plotting the tree.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import tree
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

DATA_FILE = Path(__file__).parent / "play_tennis_data.csv"


def predict_weather(model, encoders, outlook, temp, humidity, wind):
    """Encode one weather sample, predict, and decode the result."""
    new_data = pd.DataFrame(
        {
            "Outlook": [encoders["Outlook"].transform([outlook])[0]],
            "Temp": [encoders["Temp"].transform([temp])[0]],
            "Humidity": [encoders["Humidity"].transform([humidity])[0]],
            "Wind": [encoders["Wind"].transform([wind])[0]],
        }
    )
    prediction = model.predict(new_data)
    return encoders["PlayTennis"].inverse_transform(prediction)[0]


def main():
    df = pd.read_csv(DATA_FILE)
    print(df)

    # Encode every text column into numbers, keeping each encoder.
    encoders = {}
    for col in df.columns:
        encoders[col] = LabelEncoder()
        df[col] = encoders[col].fit_transform(df[col])

    X = df.drop("PlayTennis", axis=1)
    y = df["PlayTennis"]

    model = DecisionTreeClassifier(criterion="entropy", random_state=42)
    model.fit(X, y)

    print("Prediction:", predict_weather(model, encoders, "Sunny", "Cool", "High", "Strong"))
    print("Prediction:", predict_weather(model, encoders, "Sunny", "Mild", "Normal", "Strong"))

    plt.figure(figsize=(15, 8))
    tree.plot_tree(
        model,
        feature_names=list(X.columns),
        class_names=list(encoders["PlayTennis"].classes_),
        filled=True,
        rounded=True,
    )
    plt.title("Decision Tree (Entropy) - Play Tennis")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
