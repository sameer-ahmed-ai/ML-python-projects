import matplotlib.pyplot as plt

# Data
x = ["Jan", "Feb", "Mar", "Apr", "May"]  # [1, 2, 3, 4, 5]
y = [10, 20, 25, 30, 15]

# Plot
plt.plot(x, y, marker='o')
plt.xlabel('Month')
plt.ylabel('Sale (Millions)')
plt.title('Line Graph with Markers')
plt.show()
