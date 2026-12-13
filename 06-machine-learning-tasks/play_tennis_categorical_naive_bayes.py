"""Play Tennis prediction with Categorical Naive Bayes.

Concepts: OrdinalEncoder (converting text categories into numbers),
train/test split, CategoricalNB with smoothing (alpha=1), saving and
loading the trained model + encoder with joblib, accuracy.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "play_tennis.csv"
MODEL_FILE = BASE_DIR / "play_tennis_model.pkl"
ENCODER_FILE = BASE_DIR / "play_tennis_encoder.pkl"


def main():
    data = pd.read_csv(DATA_FILE)
    print(data.head())

    X = data.drop("Play_Tennis", axis=1)
    y = data["Play_Tennis"]

    # OrdinalEncoder converts each distinct text value into a number,
    # which CategoricalNB needs because it works on category codes.
    encoder = OrdinalEncoder()
    X_encoded = encoder.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=20
    )

    # alpha=1 is the smoothing parameter (avoids zero probabilities).
    model = CategoricalNB(alpha=1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))

    # Save the model and encoder so they can be reused for prediction.
    joblib.dump(model, MODEL_FILE)
    joblib.dump(encoder, ENCODER_FILE)
    print("Model and encoder saved.")

    # Load them back and predict for a new day's weather.
    loaded_model = joblib.load(MODEL_FILE)
    loaded_encoder = joblib.load(ENCODER_FILE)

    new_data = pd.DataFrame(
        {
            "Outlook": ["Sunny"],
            "Temperature": ["Hot"],
            "Humidity": ["High"],
            "Wind": ["Weak"],
        }
    )
    # transform (not fit_transform) so the saved category codes are reused.
    new_data_encoded = loaded_encoder.transform(new_data)
    print("Prediction:", loaded_model.predict(new_data_encoded)[0])


if __name__ == "__main__":
    main()
