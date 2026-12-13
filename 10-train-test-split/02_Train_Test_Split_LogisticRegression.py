from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import pandas as pd

# 20 past students: hours studied per day and result (1 = Pass, 0 = Fail)
data = pd.DataFrame({
    'hours': [0.5, 1, 1, 1.5, 2, 2, 2.5, 3, 3, 3.5,
              4, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8],
    'passed': [0, 0, 0, 0, 0, 1, 0, 0, 1, 0,
               1, 0, 1, 1, 1, 1, 1, 1, 1, 1]
})

X = data[['hours']]
y = data['passed']

# stratify keeps the same Pass/Fail ratio in both train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

print("Pass/Fail count in training:\n", y_train.value_counts())
print("Pass/Fail count in testing:\n", y_test.value_counts())

# Train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict the hidden students
test_predictions = model.predict(X_test)
print("Actual (Y):", list(y_test))
print("Predicted (Yhat):", [int(v) for v in test_predictions])
print("=====")

probability = model.predict_proba(X_test)[:, 1]   # chance of passing

result = pd.DataFrame({
    'Hours': X_test['hours'].values,
    'Actual': y_test.values,
    'Predicted': test_predictions,
    'Pass Chance %': (probability * 100).round(3)
})
print(result)

# Save predictions to a file (in the same folder as this script)
result.to_csv(Path(__file__).parent / "predicted.csv", index=False)

print("Accuracy:", accuracy_score(y_test, test_predictions))
print("Confusion Matrix:\n", confusion_matrix(y_test, test_predictions))

# Predict for a new student
me = pd.DataFrame({'hours': [4.03]})
print("Prediction for 4.03 hours:", "PASS" if model.predict(me)[0] == 1 else "FAIL")
print("Chance of passing:", round(model.predict_proba(me)[0][1] * 100, 1), "%")
