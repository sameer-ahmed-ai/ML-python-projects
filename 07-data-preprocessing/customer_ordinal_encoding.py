"""Ordinal encoding of customer review and education (Tasks 1 PA).

Concepts: OrdinalEncoder with a meaningful category order
(Poor < Average < Good and School < UG < PG).

Dataset: customer.csv (small sample dataset included beside this script;
the original CSV was not provided).
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

DATA_FILE = Path(__file__).parent / "customer.csv"


def main() -> None:
    customer_data = pd.read_csv(DATA_FILE)

    # Keep only the ordered categorical columns to encode.
    customer_ordinal = customer_data[["review", "education"]]
    print("Original Data:")
    print(customer_ordinal)

    categories = [["Poor", "Average", "Good"], ["School", "UG", "PG"]]
    encoder = OrdinalEncoder(categories=categories)
    encoded = encoder.fit_transform(customer_ordinal)

    encoded_df = pd.DataFrame(encoded, columns=["review", "education"])

    print("\nEncoder Categories:")
    print(encoder.categories_)
    print("------------------")
    print("Encoded Data:")
    print(encoded_df)


if __name__ == "__main__":
    main()
