import matplotlib.pyplot as plt

# Data
labels = ['A', 'B', 'C', 'D']
sizes = [15, 30, 45, 10]
colors = ['red', 'blue', 'green', 'orange']

# Plot
plt.pie(sizes, labels=labels, colors=colors, autopct='%0.1f%%')
plt.title('Pie Chart with Custom Colors')
plt.show()
