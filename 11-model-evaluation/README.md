# 11 - Model Evaluation

Precision, Recall and Cross Validation topics.

| File | What it does |
|---|---|
| `01_StratifiedKFold.py` | StratifiedKFold keeps the same class ratio in every fold. Iris dataset, 5 folds, accuracy of each fold and average |
| `03_CrossValidationScore.py` | `cross_val_score` does cross validation in one line. Compares Logistic Regression and KNN with mean accuracy and standard deviation |
| `04_Precision.py` | Precision = out of all predicted positive, how many were actually positive. Breast cancer dataset with confusion matrix |
| `05_Recall.py` | Recall = out of all actual positive, how many did the model catch. Same dataset/model as Precision file, so both can be compared |

Run: `python 01_StratifiedKFold.py`
