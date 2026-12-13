"""Outlier detection using the IQR method (Tasks 1.1).

Concepts: quartiles (Q1, Q3), interquartile range (IQR = Q3 - Q1),
lower/upper fences at Q1 - 1.5*IQR and Q3 + 1.5*IQR.
"""

import pandas as pd


def student_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Student": ["S01", "S02", "S03", "S04", "S05",
                        "S06", "S07", "S08", "S09", "S10"],
            "Study Hours": [2, 3, 4, 5, 6, 7, 8, 9, 10, 100],
            "Marks": [45, 50, 55, 60, 65, 70, 75, 80, 85, 95],
            "Attendance (%)": [80, 85, 90, 88, 92, 95, 90, 96, 94, 850],
        }
    )


def main() -> None:
    df = student_data()

    print("Original Dataset:")
    print(df)

    q1 = df["Study Hours"].quantile(0.25)
    q3 = df["Study Hours"].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    print("\nQ1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower Fence:", lower_fence)
    print("Upper Fence:", upper_fence)

    outliers = df[
        (df["Study Hours"] < lower_fence) | (df["Study Hours"] > upper_fence)
    ]

    print("\nOutliers:")
    print(outliers)


if __name__ == "__main__":
    main()
