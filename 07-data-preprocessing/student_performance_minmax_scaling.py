"""MinMax scaling on student performance data (Task 4, part 2).

Concepts: feature scaling, MinMaxScaler, scaling a new sample with a
scaler already fitted on the training data.

Dataset: student_performance_scaling.csv (small sample dataset included
beside this script; the original CSV was not provided).
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

DATA_FILE = Path(__file__).parent / "student_performance_scaling.csv"
FEATURES = ["StudyHours", "Attendance", "AssignmentMarks", "PreviousExamMarks"]


def main() -> None:
    df = pd.read_csv(DATA_FILE)

    print("Original Dataset:")
    print(df)

    scaler = MinMaxScaler()
    scaled_df = pd.DataFrame(scaler.fit_transform(df[FEATURES]), columns=FEATURES)

    print("\nScaled Dataset:")
    print(scaled_df.round(2))

    print("\nMinimum Values:")
    print(df[FEATURES].min())

    print("\nMaximum Values:")
    print(df[FEATURES].max())

    print("\nImportance of Feature Scaling:")
    print("Scaling brings all numerical features between 0 and 1, so no single")
    print("feature dominates the model just because of its larger range.")

    # A new student must be scaled with the same fitted scaler.
    new_student = pd.DataFrame(
        {
            "StudyHours": [7],
            "Attendance": [85],
            "AssignmentMarks": [80],
            "PreviousExamMarks": [70],
        }
    )
    scaled_student = scaler.transform(new_student)

    print("\nNew Student Scaled Values:")
    print(pd.DataFrame(scaled_student, columns=FEATURES).round(2))


if __name__ == "__main__":
    main()
