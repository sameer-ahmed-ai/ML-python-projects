"""Question 04: Pandas Sorting.

Sort a student DataFrame by marks (ascending and descending), age,
and department.
"""

import pandas as pd


def main():
    data = {
        "Name": ["Ali", "Sara", "Ahmed", "Hina", "Usman"],
        "Age": [20, 21, 19, 22, 20],
        "Department": ["CS", "AI", "CS", "SE", "AI"],
        "Marks": [78, 85, 92, 67, 88],
    }
    df = pd.DataFrame(data)

    print("1. Sorted by marks:")
    print(df.sort_values(by="Marks"))

    print("\n2. Sorted by marks (descending):")
    print(df.sort_values(by="Marks", ascending=False))

    print("\n3. Sorted by age:")
    print(df.sort_values(by="Age"))

    print("\n4. Sorted by department:")
    print(df.sort_values(by="Department"))


if __name__ == "__main__":
    main()
