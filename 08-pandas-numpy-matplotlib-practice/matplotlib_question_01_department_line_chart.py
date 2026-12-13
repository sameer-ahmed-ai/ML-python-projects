"""Matplotlib Question 01: Department Line Chart.

Plot the number of students enrolled in each department as a line
chart, with the value labelled on every point.
"""

import matplotlib.pyplot as plt


def main():
    departments = ["CS", "SE", "AI", "Cyber Security", "Data Science"]
    students = [120, 90, 75, 60, 80]

    plt.plot(departments, students, marker="o")
    plt.title("Students Enrolled in Departments")
    plt.xlabel("Departments")
    plt.ylabel("Number of Students")

    # Label each point with its student count.
    for i in range(len(students)):
        plt.text(i, students[i], str(students[i]), ha="center")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
