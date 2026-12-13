"""MinMax scaling on the Iris dataset (Task 4, part 1).

Concepts: feature scaling, MinMaxScaler (scales each feature to [0, 1]).
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler


def main() -> None:
    iris = load_iris()
    data = pd.DataFrame(iris.data, columns=iris.feature_names)

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)

    print("Original Data:")
    print(data.head())

    print("\nMinMax Scaled Data (first 5 rows):")
    print(pd.DataFrame(scaled_data, columns=iris.feature_names).head().round(3))


if __name__ == "__main__":
    main()
