import matplotlib.pyplot as plt

# Data
labels_outer = ['Group 1', 'Group 2']
sizes_outer = [60, 40]
labels_inner = ['A', 'B', 'C', 'D']
sizes_inner = [20, 15, 25, 40]

# Plot
fig, ax = plt.subplots()
ax.pie(sizes_outer, labels=labels_outer, radius=1.2, autopct='%0.1f%%',
       pctdistance=0.85, wedgeprops=dict(width=0.4))
ax.pie(sizes_inner, labels=labels_inner, radius=0.75, autopct='%0.1f%%',
       pctdistance=0.75, wedgeprops=dict(width=0.4))
plt.title('Nested Pie Chart')
plt.show()
