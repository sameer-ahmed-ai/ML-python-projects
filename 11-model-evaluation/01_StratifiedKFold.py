from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import numpy as np

# StratifiedKFold:
# Normal KFold just cuts the data into folds, so one fold may get
# mostly one class. StratifiedKFold keeps the SAME class ratio in
# every fold as in the full data. That makes testing more fair,
# specially when classes are not equal in number.

# Load iris dataset (3 flower types, 50 flowers of each)
iris = load_iris()
X = iris.data
y = iris.target

print("Full data class count:", np.bincount(y))   # [50 50 50]

# Make 5 folds, shuffle first so data is mixed properly
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accuracies = []

for fold, (train_index, test_index) in enumerate(skf.split(X, y), start=1):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Check: every test fold has equal flowers of each type
    print(f"Fold {fold} test class count:", np.bincount(y_test))

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)
    print(f"Fold {fold} accuracy:", round(accuracy, 4))

print("Average accuracy:", round(np.mean(accuracies), 4))
