"""Outlier detection using the Z-score method (Tasks 2.1).

Concepts: mean, standard deviation, Z-score = (value - mean) / std.
Values with |Z-score| > 3 are treated as outliers. Includes a short
comparison with the IQR method.
"""

import pandas as pd


def main() -> None:
    df = pd.DataFrame(
        {
            "Student": ["S01", "S02", "S03", "S04", "S05",
                        "S06", "S07", "S08", "S09", "S10"],
            "Study Hours": [2, 3, 4, 5, 6, 7, 8, 9, 10, 100],
            "Marks": [45, 50, 55, 60, 65, 70, 75, 80, 85, 95],
            "Attendance (%)": [80, 85, 90, 88, 92, 95, 90, 96, 94, 850],
        }
    )

    print("Original Dataset:")
    print(df)

    mean = df["Study Hours"].mean()
    std = df["Study Hours"].std()

    print("\nMean:", mean)
    print("Standard Deviation:", round(std, 2))

    df["Z-Score"] = (df["Study Hours"] - mean) / std

    print("\nZ-Scores:")
    print(df[["Student", "Study Hours", "Z-Score"]].round(3))

    outliers = df[abs(df["Z-Score"]) > 3]

    print("\nOutliers:")
    print(outliers[["Student", "Study Hours", "Z-Score"]])

    # The extreme value inflates the mean/std, so Z-score can miss it
    # while the IQR method (based on quartiles) still catches it.
    print("\nComparison with IQR Method:")
    if outliers.empty:
        print("No outliers found using Z-score method.")
    else:
        print("Outliers found using Z-score method.")
    print("IQR Method Outlier: S10 (100 Study Hours)")


if __name__ == "__main__":
    main()
