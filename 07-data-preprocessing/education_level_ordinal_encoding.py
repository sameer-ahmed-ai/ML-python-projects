"""Ordinal encoding of education level (Task 1).

Concepts: converting categorical data with a meaningful order into
numbers for an ML model:
    High School = 0, Bachelor = 1, Master = 2, PhD = 3
"""

import pandas as pd


def main() -> None:
    data = {
        "Student": ["Ali", "Sara", "Ahmed", "Hina", "Usman", "Ayesha"],
        "Education": ["High School", "Bachelor", "Master", "Bachelor", "PhD", "Master"],
        "Department": ["CS", "IT", "CS", "AI", "AI", "IT"],
    }
    df = pd.DataFrame(data)

    print("Original Dataset:")
    print(df)

    education_order = {
        "High School": 0,
        "Bachelor": 1,
        "Master": 2,
        "PhD": 3,
    }
    df["Education"] = df["Education"].map(education_order)

    print("\nEncoded Dataset:")
    print(df)

    print("\nEncoded Education Values:")
    print(df["Education"].tolist())


if __name__ == "__main__":
    main()
