import matplotlib.pyplot as plt
import numpy as np

# Data
np.random.seed(42)
data = np.random.normal(loc=0, scale=1, size=1000)

# Basic statistics
print(f"Min value: {data.min()}")
print(f"Max value: {data.max()}")
print(f"Mean value: {data.mean()}")
print(f"Standard deviation: {data.std()}")

# Plot
plt.hist(data, bins=[-3, -2, -1, 0, 1, 2, 3], density=True, edgecolor='b')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Histogram with Custom Bins')
plt.show()
