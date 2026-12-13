"""Pandas: Reading Student Data from DATA.txt.

Load the student records stored in the DATA.txt file beside this
script and display the data with basic summary statistics.
"""

from pathlib import Path

import pandas as pd


DATA_FILE = Path(__file__).parent / "DATA.txt"


def main():
    # DATA.txt has spaces after commas, so skipinitialspace keeps the
    # values clean.
    students = pd.read_csv(DATA_FILE, skipinitialspace=True)
    students.columns = students.columns.str.strip()

    # Remove accidental spaces around text values and ensure numeric
    # columns are numeric.
    students["Name"] = students["Name"].str.strip()
    students["Department"] = students["Department"].str.strip()
    students["Age"] = pd.to_numeric(students["Age"])
    students["Marks"] = pd.to_numeric(students["Marks"])

    print("1. Complete DataFrame:")
    print(students.to_string(index=False))

    print("\n2. First 3 rows:")
    print(students.head(3).to_string(index=False))

    print("\n3. Name and Marks:")
    print(students[["Name", "Marks"]].to_string(index=False))

    ahmed_marks = students.loc[students["Name"].eq("Ahmed"), "Marks"].iloc[0]
    print(f"\n4. Marks of Ahmed: {ahmed_marks}")

    print(f"\n5. Average marks: {students['Marks'].mean():.2f}")
    print(f"6. Highest marks: {students['Marks'].max()}")
    print(f"7. Lowest marks: {students['Marks'].min()}")


if __name__ == "__main__":
    main()
