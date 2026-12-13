"""Question 02: Pandas Filtering.

Filter students by marks and department using boolean conditions.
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

    print("1. Students with marks > 80:")
    print(df[df["Marks"] > 80])

    print("\n2. Students with marks < 70:")
    print(df[df["Marks"] < 70])

    print("\n3. Students from AI department:")
    print(df[df["Department"] == "AI"])

    print("\n4. CS students with marks > 80:")
    print(df[(df["Department"] == "CS") & (df["Marks"] > 80)])


if __name__ == "__main__":
    main()
