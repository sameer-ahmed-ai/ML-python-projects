"""Question 01: Pandas Basics.

Create a student DataFrame and display the full data, the first three
rows, selected columns, one student's marks, and summary statistics.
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

    print("1. Full DataFrame:")
    print(df)

    print("\n2. First 3 rows:")
    print(df.head(3))

    print("\n3. Name and Marks columns:")
    print(df[["Name", "Marks"]])

    print("\n4. Ahmed's marks:")
    print(df[df["Name"] == "Ahmed"]["Marks"])

    print("\n5. Average marks:")
    print(df["Marks"].mean())

    print("\n6. Highest marks:")
    print(df["Marks"].max())

    print("\n7. Lowest marks:")
    print(df["Marks"].min())


if __name__ == "__main__":
    main()
