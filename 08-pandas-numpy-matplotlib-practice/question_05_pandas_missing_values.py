"""Question 05: Handling Missing Values in Pandas.

Detect missing marks, then replace them first with 0 and then with
the average marks.
"""

import pandas as pd


def main():
    df = pd.DataFrame(
        {
            "Name": ["Ali", "Sara", "Ahmed", "Hina", "Usman"],
            "Marks": [78, None, 92, None, 88],
        }
    )

    print("1. DataFrame:")
    print(df)

    print("\n2. Missing values:")
    print(df.isnull())

    print("\n3. Count of missing values:")
    print(df.isnull().sum())

    df_zero = df.fillna(0)
    print("\n4. Missing marks replaced with 0:")
    print(df_zero)

    # Recreate the original data so the average is calculated from the
    # available marks only, not from the zero-filled version.
    df = pd.DataFrame(
        {
            "Name": ["Ali", "Sara", "Ahmed", "Hina", "Usman"],
            "Marks": [78, None, 92, None, 88],
        }
    )
    print("\n5. DataFrame created again:")
    print(df)

    average_marks = df["Marks"].mean()
    df_avg = df.fillna(average_marks)
    print("\n6. Missing marks replaced with average marks:")
    print(df_avg)


if __name__ == "__main__":
    main()
