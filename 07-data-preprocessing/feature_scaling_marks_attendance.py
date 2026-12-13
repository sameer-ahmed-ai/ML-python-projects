"""Feature scaling: MinMax on Marks, StandardScaler on Attendance (Tasks 4.1).

Concepts: MinMaxScaler (scales to [0, 1]) and StandardScaler
(mean 0, standard deviation 1).
"""

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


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

    df["Marks_MinMax"] = MinMaxScaler().fit_transform(df[["Marks"]])
    df["Attendance_Standardized"] = StandardScaler().fit_transform(
        df[["Attendance (%)"]]
    )

    print("\nTransformed Values:")
    print(
        df[
            ["Student", "Marks", "Marks_MinMax",
             "Attendance (%)", "Attendance_Standardized"]
        ].round(3)
    )


if __name__ == "__main__":
    main()
