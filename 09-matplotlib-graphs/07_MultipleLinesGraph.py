import matplotlib.pyplot as plt

# Data
x1 = [1, 2, 3, 4, 5]
y1 = [10, 20, 25, 30, 35]

x2 = [1, 2, 3, 4, 5]
y2 = [15, 18, 22, 27, 32]

x3 = [1, 7, 3, 4, 5]
y3 = [35, 28, 12, 47, 12]

# Plot
plt.plot(x1, y1, label='Line 1')
plt.plot(x2, y2, label='Line 2')
plt.plot(x3, y3, label='Line 3')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.title('Line Graph with Multiple Lines')
plt.legend()
plt.show()
