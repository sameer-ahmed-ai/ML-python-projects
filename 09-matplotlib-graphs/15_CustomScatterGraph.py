import matplotlib.pyplot as plt

# Data
x = [1, 2, 3, 4, 5]
y = [10, 15, 20, 25, 30]
sizes = [100, 200, 300, 400, 500]
colors = ['red', 'blue', 'green', 'orange', 'purple']

# Plot
plt.scatter(x, y, s=sizes, c=colors, alpha=0.9)
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.title('Scatter Plot with Different Colors and Sizes')
plt.show()
