# Outlier Detection using Percentile method
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# load dataset (file is in same folder as this script)
df = pd.read_csv(Path(__file__).parent / "placement.csv")
print(df.head())
print("Shape before removing outliers:", df.shape)

# boxplot before removing outliers
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.boxplot(df['cgpa'])
plt.title('CGPA - Before Removing Outliers')

# keep data between 1st and 99th percentile
# (values outside this range are extreme, so we treat them as outliers)
lower_limit = df['cgpa'].quantile(0.01)
upper_limit = df['cgpa'].quantile(0.99)
print("Lower Limit (1st percentile):", lower_limit)
print("Upper Limit (99th percentile):", upper_limit)

# outliers are values outside the limits
outliers = df[(df['cgpa'] < lower_limit) | (df['cgpa'] > upper_limit)]
print("Outliers found:", len(outliers))
print(outliers)

# remove outliers
new_df = df[(df['cgpa'] >= lower_limit) & (df['cgpa'] <= upper_limit)]
print("Outliers removed:", len(df) - len(new_df))
print("Shape after removing outliers:", new_df.shape)

# boxplot after removing outliers
plt.subplot(1, 2, 2)
plt.boxplot(new_df['cgpa'])
plt.title('CGPA - After Removing Outliers')
plt.tight_layout()
plt.show()
