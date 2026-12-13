import matplotlib.pyplot as plt
import numpy as np

# Squares of numbers from 0 to 9
data = [x**2 for x in range(10)]
print(data)

# Data
x = [1, 2, 3, 4, 5]
y = [10, 15, 20, 25, 30]

# Fit a linear regression line
slope, intercept = np.polyfit(x, y, 1)
fit_line = [slope * i + intercept for i in x]

# Plot
plt.scatter(x, y)
plt.plot(x, fit_line, color='red')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.title('Scatter Plot with Regression Line')
plt.show()
