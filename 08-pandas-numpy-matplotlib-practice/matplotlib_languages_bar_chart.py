"""Matplotlib: Department Votes Bar Chart.

Plot votes for five departments/fields as a bar chart.
"""

import matplotlib.pyplot as plt


def main():
    languages = [
        "Computer Science",
        "Software Engineering",
        "Artificial Intelligence",
        "Cyber Security",
        "Data Science",
    ]
    votes = [120, 90, 80, 110, 70]

    plt.bar(languages, votes)
    plt.title("Votes by Department")
    plt.xlabel("Department")
    plt.ylabel("Votes")

    # Rotate the long department names so they do not overlap.
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
