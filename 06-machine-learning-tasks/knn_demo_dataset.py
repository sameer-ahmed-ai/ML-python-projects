"""Generic KNN classifier that works on any CSV dataset.

Concepts: train/test split, one-hot encoding text features with
pd.get_dummies, filling missing values, StandardScaler, KNN, accuracy,
predicting the class of a new sample entered by the user.

The dataset is loaded from demo_dataset.csv beside this script. To use
your own data, replace that file and enter your target column name when
asked (pressing Enter / no input uses the sample default "Outcome").
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).parent / "demo_dataset.csv"
DEFAULT_TARGET = "Outcome"


def ask(prompt, default):
    """Read input, falling back to a sample value when there is none."""
    try:
        value = input(prompt).strip()
    except EOFError:
        return default
    return value or default


def main():
    data = pd.read_csv(DATA_FILE)
    print("Columns:", data.columns.tolist())

    target_column = ask("Enter the class/target column name: ", DEFAULT_TARGET)

    # Remove rows where the target class is missing.
    data = data.dropna(subset=[target_column])
    X = data.drop(columns=[target_column])
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Encode text features and make train/test columns match.
    X_train = pd.get_dummies(X_train)
    feature_columns = X_train.columns
    X_test = pd.get_dummies(X_test).reindex(columns=feature_columns, fill_value=0)

    # Fill missing feature values using training data.
    fill_values = X_train.median()
    X_train = X_train.fillna(fill_values).fillna(0)
    X_test = X_test.fillna(fill_values).fillna(0)

    # Scale features (fit on training data only).
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train and evaluate the model.
    model = KNeighborsClassifier(n_neighbors=min(5, len(y_train)))
    model.fit(X_train, y_train)
    print("Test accuracy:", accuracy_score(y_test, model.predict(X_test)))

    # Enter a new sample in the displayed feature order. With no input,
    # the first dataset row is used as the sample.
    print("Feature order:", X.columns.tolist())
    sample_text = ask(
        "Enter the new sample values, separated by commas: ",
        ",".join(str(value) for value in X.iloc[0]),
    )
    sample_values = [value.strip() for value in sample_text.split(",")]
    new_sample = pd.DataFrame([sample_values], columns=X.columns)
    new_sample = new_sample.astype(X.dtypes.to_dict())
    new_sample = pd.get_dummies(new_sample).reindex(
        columns=feature_columns, fill_value=0
    )
    new_sample = new_sample.fillna(fill_values).fillna(0)
    new_sample = scaler.transform(new_sample)

    print("Predicted class:", model.predict(new_sample)[0])


if __name__ == "__main__":
    main()
