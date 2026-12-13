"""Task 2: simple Linear Regression on a small marks dataset.

Task: make an array of the dataset discussed in class, separate NumPy
arrays for X and y, train a Linear Regression model, show the slope (m)
and y-intercept (c), then take an input value and show predicted marks.

Concepts: LinearRegression, coef_ (slope m), intercept_ (c), prediction.
The fitted line follows y = m * x + c.
"""

import numpy as np
from sklearn.linear_model import LinearRegression

SAMPLE_INPUT = 6  # used when no input is given


def main():
    # Dataset discussed in class: X = study units, y = marks.
    X_marks = np.array([[1], [2], [3], [4], [5]])
    y_marks = np.array([55, 60, 65, 70, 75])

    model = LinearRegression()
    model.fit(X_marks, y_marks)

    print("Slope (m):", model.coef_[0])
    print("Y-intercept (c):", model.intercept_)

    try:
        input_text = input("Enter an X value to predict marks: ").strip()
    except EOFError:
        input_text = ""
    input_value = float(input_text) if input_text else SAMPLE_INPUT
    if not input_text:
        print("Using sample input:", input_value)

    predicted_marks = model.predict(np.array([[input_value]]))[0]
    print(f"Predicted marks: {predicted_marks:.2f}")


if __name__ == "__main__":
    main()
