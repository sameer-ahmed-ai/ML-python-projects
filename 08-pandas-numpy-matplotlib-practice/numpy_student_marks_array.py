"""NumPy: Student Marks Array Practice.

Create an 8x5 NumPy array of student marks (8 students, 5 subjects)
and practise row sums, array properties, summary statistics, and
boolean filtering.
"""

import numpy as np


def main():
    arr = np.array(
        [
            [12, 56, 86, 53, 24],
            [90, 76, 34, 67, 89],
            [67, 45, 23, 86, 32],
            [90, 15, 76, 89, 53],
            [82, 54, 78, 24, 67],
            [87, 55, 78, 48, 70],
            [62, 94, 78, 84, 97],
            [80, 58, 74, 29, 87],
        ]
    )

    # axis=1 sums across the subjects for each student (row).
    print("Sum of Arr:", arr.sum(axis=1))
    print("Data Type of Arr:", type(arr))
    print("First Student Marks:", arr[0])
    print("Last Student Marks:", arr[-1])

    print("Shape of Arr:", arr.shape)
    print("Size of arr:", arr.size)

    print("Avg:", arr.mean())
    print("min:", arr.min())
    print("max:", arr.max())

    # Boolean filtering returns only the values that match.
    print("Greater than Min -->", arr[arr > arr.min()])
    print("Less than max -->", arr[arr < arr.max()])
    print("Greater than 80 -->", arr[arr > 80])


if __name__ == "__main__":
    main()
