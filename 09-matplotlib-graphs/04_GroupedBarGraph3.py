import numpy as np
import matplotlib.pyplot as plt

# Data
categories = ['A', 'B', 'C', 'D', 'E', 'F']
values1 = [23, 45, 56, 78, 32, 22]
values2 = [40, 35, 60, 55, 25, 90]
values3 = [40, 15, 20, 25, 55, 20]

# Plot
x = np.arange(len(categories))  # return list from 0 to mentioned value (excluded)
width = 0.25

fig, ax = plt.subplots()

rects1 = ax.bar(x - width, height=values1, width=width, label='Fall-23')
rects2 = ax.bar(x, height=values2, width=width, label='Spring-24')
rects3 = ax.bar(x + width, height=values3, width=width, label='Fall-24')

ax.set_xlabel('Categories')
ax.set_ylabel('Values')
ax.set_title('Grouped Bar Graph')
ax.set_xticks(x)  # np.array([0, 1, 2, 3, 4, 5])
ax.set_xticklabels(categories)
ax.legend()

plt.show()
