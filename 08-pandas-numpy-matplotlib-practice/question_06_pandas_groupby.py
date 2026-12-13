"""Question 06: Pandas GroupBy.

Group students by department and calculate the number of students,
average marks, and highest marks for each department.
"""

import pandas as pd


def main():
    df = pd.DataFrame(
        {
            "Name": ["Ali", "Sara", "Ahmed", "Hina", "Usman", "Ayesha"],
            "Department": ["CS", "AI", "CS", "SE", "AI", "CS"],
            "Marks": [78, 85, 92, 67, 88, 75],
        }
    )

    print("1. Number of students in each department:")
    print(df.groupby("Department")["Name"].count())

    print("\n2. Average marks of each department:")
    print(df.groupby("Department")["Marks"].mean())

    print("\n3. Highest marks in each department:")
    print(df.groupby("Department")["Marks"].max())


if __name__ == "__main__":
    main()
