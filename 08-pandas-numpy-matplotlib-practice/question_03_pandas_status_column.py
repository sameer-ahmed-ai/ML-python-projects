"""Question 03: Adding Status and Percentage Columns.

Add a Pass/Fail status column and a marks percentage column to a
student DataFrame.
"""

import pandas as pd


def check_status(marks):
    """Return 'Pass' for marks of 50 or above, otherwise 'Fail'."""
    if marks >= 50:
        return "Pass"
    return "Fail"


def main():
    data = {
        "Name": ["Ali", "Sara", "Ahmed", "Hina", "Usman"],
        "Age": [20, 21, 19, 22, 20],
        "Department": ["CS", "AI", "CS", "SE", "AI"],
        "Marks": [78, 85, 92, 67, 88],
    }
    df = pd.DataFrame(data)

    # Apply the function to every value in the Marks column.
    df["Status"] = df["Marks"].apply(check_status)
    df["Marks_Percentage"] = (df["Marks"] / 100) * 100

    print(df)


if __name__ == "__main__":
    main()
