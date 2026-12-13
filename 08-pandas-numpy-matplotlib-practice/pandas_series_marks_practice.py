"""Pandas Series: Marks Practice.

Practise common Series operations: arithmetic, summary statistics,
comparison, filtering, sorting, unique values, value counts, missing
value checks, and filling missing values.
"""

import pandas as pd


def main():
    marks = pd.Series([12, 34, 67, 82, 9, 12])
    print("Marks:")
    print(marks)

    print("\nMarks + 5:")
    print(marks + 5)

    print("\nMean:", marks.mean())
    print("Max:", marks.max())
    print("Min:", marks.min())
    print("Sum:", marks.sum())
    print("Count:", marks.count())
    print("Std:", marks.std())

    # Comparison returns True/False for every value.
    print("\nMarks > 80 (comparison):")
    print(marks > 80)

    # Filtering keeps only the values greater than 80.
    print("\nMarks > 80 (filtering):")
    print(marks[marks > 80])

    print("\nSorted ascending:")
    print(marks.sort_values())

    print("\nSorted descending:")
    print(marks.sort_values(ascending=False))

    print("\nUnique values:")
    print(marks.unique())

    print("\nValue counts:")
    print(marks.value_counts())

    print("\nMissing values:")
    print(marks.isnull())

    # Count missing values. Note: isnull() is a method call, so the
    # parentheses are required before .sum().
    print("\nCount of missing values:", marks.isnull().sum())

    # Filling missing values with 0.
    print("\nMissing values filled with 0:")
    print(marks.fillna(0))

    # Filling missing values with the mean.
    print("\nMissing values filled with the mean:")
    print(marks.fillna(marks.mean()))


if __name__ == "__main__":
    main()
