"""Decision Tree (entropy) on the will-purchase dataset.

Concepts: OneHotEncoder inside a ColumnTransformer, DecisionTreeClassifier
with criterion="entropy" (information gain), printing the tree as text
rules with export_text, and drawing it with plot_tree.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

DATA_FILE = Path(__file__).parent / "willPurchaseDataset.csv"


def main():
    df = pd.read_csv(DATA_FILE)
    X = df.iloc[:, :-1]  # all columns except the last
    y = df.iloc[:, -1]  # last column is the target

    # One-hot encode the text features (Age, Salary).
    ct = ColumnTransformer(
        transformers=[("encoder", OneHotEncoder(handle_unknown="ignore"), X.columns)]
    )
    X_encoded = ct.fit_transform(X)

    model = DecisionTreeClassifier(criterion="entropy", random_state=42)
    model.fit(X_encoded, y)

    # Predict for one new customer.
    test_sample = pd.DataFrame({"Age": ["Adult"], "Salary": ["Low"]})
    test_encoded = ct.transform(test_sample)
    result = model.predict(test_encoded)
    print("Predicted Result for Test Sample:", result[0])

    # Show the learned decision rules as text.
    rules = export_text(model, feature_names=list(ct.get_feature_names_out()))
    print("Decision Rules:")
    print(rules)

    # Draw the decision tree.
    plt.figure(figsize=(12, 7))
    plot_tree(
        model,
        feature_names=list(ct.get_feature_names_out()),
        class_names=[str(c) for c in model.classes_],
        filled=True,
    )
    plt.title("Decision Tree (Entropy) - Will Purchase")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
