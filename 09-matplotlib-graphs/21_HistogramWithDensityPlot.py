import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Data
np.random.seed(42)
data = np.random.normal(loc=0, scale=5, size=1000)

# Plot : kde = Kernel Density Estimation
sns.histplot(data, kde=True)
plt.xlabel('Value')
plt.ylabel('Density')
plt.title('Histogram with Density Plot')
plt.show()
