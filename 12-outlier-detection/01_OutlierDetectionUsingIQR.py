# Outlier Detection using IQR method
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# load dataset (file is in same folder as this script)
df = pd.read_csv(Path(__file__).parent / "weight-height.csv")
print(df.head())
print("Shape before removing outliers:", df.shape)

# boxplot before removing outliers
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.boxplot(df['Weight'])
plt.title('Weight - Before Removing Outliers')

# IQR = Q3 - Q1
Q1 = df['Weight'].quantile(0.25)
Q3 = df['Weight'].quantile(0.75)
IQR = Q3 - Q1
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

# lower and upper limit
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

# outliers are values outside the limits
outliers = df[(df['Weight'] < lower_limit) | (df['Weight'] > upper_limit)]
print("Outliers found:", len(outliers))
print(outliers)

# remove outliers
new_df = df[(df['Weight'] >= lower_limit) & (df['Weight'] <= upper_limit)]
print("Shape after removing outliers:", new_df.shape)

# boxplot after removing outliers
plt.subplot(1, 2, 2)
plt.boxplot(new_df['Weight'])
plt.title('Weight - After Removing Outliers')
plt.tight_layout()
plt.show()
