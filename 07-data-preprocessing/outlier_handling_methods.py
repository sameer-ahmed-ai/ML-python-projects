"""Outlier handling methods (Tasks 3.1).

Concepts: removing outliers with IQR fences, winsorization (clipping
values to the fences), and log transformation (log1p), with a final
comparison of the three approaches.
"""

import numpy as np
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

    q1 = df["Study Hours"].quantile(0.25)
    q3 = df["Study Hours"].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    print("\nLower Fence:", lower_fence)
    print("Upper Fence:", upper_fence)

    # Method 1: remove rows outside the fences.
    cleaned_data = df[
        (df["Study Hours"] >= lower_fence) & (df["Study Hours"] <= upper_fence)
    ]
    print("\nDataset After Removing Outliers:")
    print(cleaned_data)

    # Method 2: winsorization - clip extreme values to the fences.
    winsorized_data = df.copy()
    winsorized_data["Study Hours"] = winsorized_data["Study Hours"].clip(
        lower=lower_fence, upper=upper_fence
    )
    print("\nDataset After Winsorization:")
    print(winsorized_data)

    # Method 3: log transformation - compresses large values.
    transformed_data = df.copy()
    transformed_data["Study Hours"] = np.log1p(transformed_data["Study Hours"])
    print("\nDataset After Log Transformation:")
    print(transformed_data.round(3))

    comparison = pd.DataFrame(
        {
            "Original": df["Study Hours"],
            "After Winsorization": winsorized_data["Study Hours"],
            "After Log Transformation": transformed_data["Study Hours"],
        }
    )
    print("\nFinal Comparison:")
    print(comparison.round(3))

    print("\nNumber of Records:")
    print("Original Dataset:", len(df))
    print("After Removing Outliers:", len(cleaned_data))
    print("After Winsorization:", len(winsorized_data))
    print("After Log Transformation:", len(transformed_data))


if __name__ == "__main__":
    main()
