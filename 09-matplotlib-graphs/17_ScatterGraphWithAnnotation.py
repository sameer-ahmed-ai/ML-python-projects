import matplotlib.pyplot as plt

# Data
x = [1, 2, 3, 4, 5]
y = [10, 15, 20, 25, 30]

# Plot
plt.scatter(x, y)
for i, txt in enumerate(y):
    plt.annotate(txt, (x[i], y[i]))
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.title('Scatter Plot with Annotation')
plt.show()
