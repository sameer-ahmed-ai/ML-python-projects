import matplotlib.pyplot as plt

# Data
x = [1, 2, 3, 4, 5, 7, 4, 6, 9, 1]
y = [10, 5, 12, 25, 30, 35, 40, 45, 50, 13]

# Plot
plt.scatter(x, y)

# y = [5, 15, 22, 15, 20, 15, 30, 25, 40]
# plt.scatter(x, y)

plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.title('Simple Scatter Plot')
plt.show()
