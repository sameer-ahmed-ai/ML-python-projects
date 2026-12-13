"""Matplotlib Question 02: Midterm vs Final Bar Chart.

Compare midterm and final marks for five students using a grouped
bar chart.
"""

import matplotlib.pyplot as plt


def main():
    students = ["Sameer", "Ahmed", "Ali", "Hina", "Usman"]
    midterm = [65, 72, 85, 70, 60]
    final = [78, 80, 88, 75, 72]

    # Bar positions must be a range of indexes (0 to 4), not the
    # length of the list, so each student gets one pair of bars.
    x = range(len(students))

    plt.bar(x, midterm, width=0.4, label="Midterm")
    plt.bar([i + 0.4 for i in x], final, width=0.4, label="Final")

    plt.title("Midterm vs Final Marks")
    plt.xlabel("Students")
    plt.ylabel("Marks")

    # Centre the student names under each pair of bars.
    plt.xticks([i + 0.2 for i in x], students)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
