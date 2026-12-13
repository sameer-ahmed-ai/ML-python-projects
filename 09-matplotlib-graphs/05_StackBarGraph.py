import matplotlib.pyplot as plt

# Data
categories = ['A', 'B', 'C', 'D', 'E']
values1 = [20, 45, 56, 78, 32]
values2 = [40, 35, 60, 55, 25]
values3 = [40, 35, 60, 55, 25]

# top = [values1[x] + values2[x] for x in range(len(values1))]

# Plot
plt.bar(categories, values1, label='Group 1', color='r')
plt.bar(categories, values2, label='Group 2', bottom=values1)
# plt.bar(categories, values3, label='Group 3', bottom=top)
plt.xlabel('Categories')
plt.ylabel('Values')
plt.title('Stacked Bar Graph')
plt.legend()
plt.show()
