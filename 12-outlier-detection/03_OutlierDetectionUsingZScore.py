# Outlier Detection using Z-Score method
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# load dataset (file is in same folder as this script)
df = pd.read_csv(Path(__file__).parent / "weight-height.csv")
print(df.head())
print("Shape before removing outliers:", df.shape)

# mean and standard deviation of Weight
mean = df['Weight'].mean()
std = df['Weight'].std()
print("Mean:", mean)
print("Standard Deviation:", std)

# z-score tells how many std away a value is from the mean
df['zscore'] = (df['Weight'] - mean) / std
print(df.head())

# if z-score is more than 3 or less than -3, it is an outlier
outliers = df[(df['zscore'] > 3) | (df['zscore'] < -3)]
print("Outliers found:", len(outliers))
print(outliers)

# remove outliers
new_df = df[(df['zscore'] >= -3) & (df['zscore'] <= 3)]
print("Shape after removing outliers:", new_df.shape)

# histogram before and after removing outliers
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(df['Weight'], edgecolor='black')
plt.title('Weight - Before Removing Outliers')
plt.xlabel('Weight')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
plt.hist(new_df['Weight'], edgecolor='black')
plt.title('Weight - After Removing Outliers')
plt.xlabel('Weight')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()
