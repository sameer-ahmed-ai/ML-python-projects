import matplotlib.pyplot as plt

# Data
labels = ['A', 'B', 'C', 'D']
sizes = [15, 30, 45, 10]
explode = (0, 0.05, 0, 0)  # "explode" the 2nd slice (B)

# Plot
plt.pie(sizes, explode=explode, labels=labels, autopct='%0.2f%%')
plt.title('Exploded Pie Chart')
plt.show()
