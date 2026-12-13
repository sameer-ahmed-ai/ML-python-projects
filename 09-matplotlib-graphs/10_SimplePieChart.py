import matplotlib.pyplot as plt

# Data
labels = ['A', 'B', 'C', 'D']
sizes = [100, 100, 100, 100]

# Plot
plt.pie(sizes, labels=labels, autopct='%0.3f%%')
plt.title('Simple Pie Chart')
plt.show()
