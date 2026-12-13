"""Matplotlib Question 03: Working Hours Histogram.

Show the distribution of weekly working hours for 20 employees as a
histogram.
"""

import matplotlib.pyplot as plt


def main():
    hours = [
        35, 38, 40, 42, 39, 45, 41, 40, 37, 44,
        43, 39, 36, 40, 42, 45, 38, 41, 40, 43,
    ]

    plt.hist(hours, bins=5, edgecolor="black")
    plt.title("Distribution of Weekly Working Hours")
    plt.xlabel("Working Hours")
    plt.ylabel("Number of Employees")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
