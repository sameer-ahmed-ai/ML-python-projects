"""KNN with a preprocessing pipeline - phone sales category.

Brand is one-hot encoded and the numeric features are scaled inside a
single Pipeline, then KNN predicts the sales category of a phone
entered by the user (sample values are used if no input is given).

Dataset: PhonesData.csv (sample data included in this folder)
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "PhonesData.csv"
FEATURES = ["brand", "ram", "storage", "battery", "price"]
NUMERIC_FEATURES = ["ram", "storage", "battery", "price"]
TARGET = "salesCategory"
K_NEIGHBORS = 3


def ask(prompt, sample):
    """Ask for input, falling back to the sample value on EOF/empty."""
    try:
        value = input(prompt).strip()
    except EOFError:
        return sample
    return value if value else sample


def main():
    data = pd.read_csv(DATA_FILE)

    missing_columns = set(FEATURES + [TARGET]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")
    if data.empty:
        raise ValueError("PhonesData.csv must contain at least one data row.")

    X = data[FEATURES]
    y = data[TARGET]

    preprocessor = ColumnTransformer(
        transformers=[
            ("brand", OneHotEncoder(handle_unknown="ignore"), ["brand"]),
            ("numbers", StandardScaler(), NUMERIC_FEATURES),
        ]
    )

    model = make_pipeline(
        preprocessor,
        KNeighborsClassifier(n_neighbors=min(K_NEIGHBORS, len(data))),
    )
    model.fit(X, y)

    new_phone = pd.DataFrame(
        [
            {
                "brand": ask("Brand: ", "Samsung"),
                "ram": float(ask("RAM (GB): ", "8")),
                "storage": float(ask("Storage (GB): ", "128")),
                "battery": float(ask("Battery (mAh): ", "5000")),
                "price": float(ask("Price: ", "85000")),
            }
        ],
        columns=FEATURES,
    )

    print(f"Predicted sales category: {model.predict(new_phone)[0]}")


if __name__ == "__main__":
    main()
