# 07 — Data Preprocessing

Python coursework on preparing data for machine learning: feature scaling,
categorical encoding, missing-value handling, outlier detection/handling,
imbalanced-dataset balancing, and PCA dimensionality reduction.

## Files

| File | What it does |
| --- | --- |
| `iris_minmax_scaling.py` | MinMaxScaler on the Iris dataset features (Task 4, part 1) |
| `student_performance_minmax_scaling.py` | MinMaxScaler on student performance data, min/max values, and scaling a new student (Task 4, part 2) |
| `customer_ordinal_encoding.py` | OrdinalEncoder for customer `review` (Poor/Average/Good) and `education` (School/UG/PG) |
| `education_level_ordinal_encoding.py` | Ordinal encoding of education level: High School=0, Bachelor=1, Master=2, PhD=3 |
| `missing_values_linear_regression.py` | Missing values + categorical data handled with imputers/one-hot encoding, then Linear Regression to predict marks |
| `missing_values_logistic_regression.py` | Same preprocessing, then Logistic Regression to predict Pass/Fail |
| `imbalanced_dataset_balancing.py` | Class distribution plot, undersampling, oversampling and SMOTE compared with Logistic Regression (accuracy, precision, recall, F1, confusion matrix) |
| `outlier_detection_iqr.py` | Outlier detection with the IQR fence method (Tasks 1.1) |
| `outlier_detection_zscore.py` | Outlier detection with Z-scores, compared with the IQR method (Tasks 2.1) |
| `outlier_handling_methods.py` | Removing outliers, winsorization and log transformation compared (Tasks 3.1) |
| `feature_scaling_marks_attendance.py` | MinMaxScaler on Marks and StandardScaler on Attendance (Tasks 4.1) |
| `pca_3d_to_2d.py` | PCA explained (mean, covariance, eigenvalues/eigenvectors) and 3D → 2D reduction with a scatter plot |

## Datasets

The original CSV files were not available, so small **sample datasets** are
included beside the scripts so every file runs as-is:

| Dataset | Used by |
| --- | --- |
| `student_performance_scaling.csv` | `student_performance_minmax_scaling.py` |
| `customer.csv` | `customer_ordinal_encoding.py` |
| `credit_risk_dataset.csv` | `imbalanced_dataset_balancing.py` (240 rows, imbalanced `loan_status`: 190 Approved / 50 Rejected) |

Replace these with the real datasets (keeping the same column names) to run
the scripts on the original data.

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib imbalanced-learn
python iris_minmax_scaling.py
```

> **Note:** `imbalanced_dataset_balancing.py` needs the extra
> **imbalanced-learn** package (`pip install imbalanced-learn`) for
> `RandomUnderSampler`, `RandomOverSampler` and `SMOTE`. All other scripts
> only need pandas, NumPy, scikit-learn and matplotlib.
