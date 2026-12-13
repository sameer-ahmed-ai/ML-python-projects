from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, recall_score

# Recall:
# Out of all the ACTUAL positive cases,
# how many did the model catch?
#
# Recall = TP / (TP + FN)
# TP = True Positive  (predicted sick, actually sick)
# FN = False Negative (predicted healthy, actually sick)
#
# High recall means: model misses very few sick patients.
# In medical cases recall is very important, because missing
# a sick patient (FN) is more dangerous than a false alarm.

# Load breast cancer dataset (same data/model as Precision file)
data = load_breast_cancer()
X = data.data
y = 1 - data.target   # make 1 = malignant (sick), 0 = benign (healthy)

# 80% train, 20% test, stratify keeps same sick/healthy ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scale the data first, then Logistic Regression
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Confusion matrix: [[TN, FP], [FN, TP]]
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

tn, fp, fn, tp = cm.ravel()
print("True Positive (TP):", tp)
print("False Negative (FN):", fn)

recall = recall_score(y_test, y_pred)
print("Recall:", round(recall, 4))
print(f"Meaning: there were {tp + fn} actually sick patients,")
print(f"model caught {tp} of them and missed {fn}.")
