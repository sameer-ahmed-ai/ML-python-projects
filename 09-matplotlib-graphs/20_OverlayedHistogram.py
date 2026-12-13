import matplotlib.pyplot as plt
import numpy as np

# Data
np.random.seed(42)
data1 = np.random.normal(loc=0, scale=1, size=1000)
data2 = np.random.normal(loc=2, scale=1, size=1000)

# Plot
plt.hist(data1, bins=30, alpha=1, label='Data 1')
plt.hist(data2, bins=30, alpha=0.5, label='Data 2')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Overlayed Histograms')
plt.legend()
plt.show()
