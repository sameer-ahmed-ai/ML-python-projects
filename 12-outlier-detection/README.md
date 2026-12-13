# 12 - Outlier Detection

Dealing with outliers using three methods:

| File | Method |
|---|---|
| `01_OutlierDetectionUsingIQR.py` | IQR method — values below Q1 - 1.5×IQR or above Q3 + 1.5×IQR are outliers (Weight column) |
| `02_OutlierDetectionUsingPercentile.py` | Percentile method — values outside the 1st–99th percentile range are outliers (cgpa column) |
| `03_OutlierDetectionUsingZScore.py` | Z-Score method — values with z-score above 3 or below -3 are outliers (Weight column) |

Each script prints the outliers found, shows the dataset shape before/after removing them, and draws a plot before/after.

## Datasets

- `weight-height.csv` — Gender, Height, Weight (sample data)
- `placement.csv` — cgpa, iq, placed (sample data)

**Run:** `python 01_OutlierDetectionUsingIQR.py`
