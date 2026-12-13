import matplotlib.pyplot as plt
import numpy as np

# Data
data = [1, 2, 3, 4, 5, 6, 8, 8, 9, 8, 9, 8, 9, 8, 9, 9, 10]

# Plot histogram of the data
plt.figure()
plt.hist(data, alpha=1, color='g', edgecolor='b')
plt.title('Histogram of Random Samples from Normal Distribution')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()

# Data
np.random.seed(42)
data = np.random.normal(loc=50, scale=1, size=1000)

# Plot histogram of the generated data
plt.figure()
plt.hist(data)
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Simple Histogram')
plt.show()
