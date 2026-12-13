from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# cross_val_score:
# It does cross validation in one line. It splits the data into
# folds, trains the model on some folds, tests on the remaining
# fold, and repeats this for every fold. In the end it gives one
# score for each fold, so we can see the average performance.
# This is better than one train/test split because the model is
# tested on different parts of the data, not just one part.

# Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Model 1: Logistic Regression, cv=5 means 5 folds
model1 = LogisticRegression(max_iter=1000)
scores1 = cross_val_score(model1, X, y, cv=5)

print("Logistic Regression scores:", scores1.round(4))
print("Mean accuracy:", round(scores1.mean(), 4))
print("Standard deviation:", round(scores1.std(), 4))

# Model 2: KNN, to compare both models
model2 = KNeighborsClassifier(n_neighbors=3)
scores2 = cross_val_score(model2, X, y, cv=5)

print("\nKNN scores:", scores2.round(4))
print("Mean accuracy:", round(scores2.mean(), 4))
print("Standard deviation:", round(scores2.std(), 4))

# Simple meaning:
# Mean = average accuracy of all folds
# Standard deviation = how much scores change from fold to fold
# Small standard deviation means model performance is stable
