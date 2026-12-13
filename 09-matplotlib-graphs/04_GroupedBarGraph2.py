import numpy as np
import matplotlib.pyplot as plt

# Data
categories = ['A', 'B', 'C', 'D', 'E', 'F']
values1 = [23, 45, 56, 78, 32, 22]
values2 = [40, 35, 60, 55, 25, 90]

# Returns list from 0 to mentioned value (excluded)
x = np.arange(len(categories))
width = 0.4

fig, ax = plt.subplots()

# Named parameter
ax.bar(x=x - width / 2, height=values1, width=width, label='Fall-23', color='black')
ax.bar(x + width / 2, values2, width, label='Spring-24')  # mixed

ax.set_xlabel('Categories')
ax.set_ylabel('Values')
ax.set_title('Grouped Bar Graph')
ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.legend()

plt.show()
