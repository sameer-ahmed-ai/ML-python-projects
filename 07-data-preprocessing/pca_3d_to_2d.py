"""Principal Component Analysis (PCA): reducing 3D data to 2D.

Concepts: dimensionality reduction. PCA finds new axes (principal
components) that capture the most variance in the data.

How PCA works:
    1. Find the mean of each feature and centre the data.
    2. Find the covariance matrix of the centred data.
    3. Find the eigenvalues and eigenvectors of the covariance matrix.
       Eigenvectors give the directions of the principal components and
       eigenvalues give the variance along each direction.
    4. Project the data onto the top components (here: 3D -> 2D).
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main() -> None:
    # Synthetic correlated 3D data (3 features).
    rng = np.random.default_rng(42)
    base = rng.normal(0, 1, size=(150, 1))
    X = np.hstack(
        [
            base + rng.normal(0, 0.4, size=(150, 1)),
            2 * base + rng.normal(0, 0.5, size=(150, 1)),
            -base + rng.normal(0, 0.6, size=(150, 1)),
        ]
    )

    print("Original Data Shape:", X.shape)
    print("Feature Means:", X.mean(axis=0).round(3))

    # Scale first so every feature contributes fairly.
    X_scaled = StandardScaler().fit_transform(X)

    # Covariance matrix and its eigenvalues/eigenvectors (the PCA steps).
    covariance = np.cov(X_scaled, rowvar=False)
    eigenvalues, _ = np.linalg.eig(covariance)
    print("\nCovariance Matrix:")
    print(covariance.round(3))
    print("Eigenvalues:", np.sort(eigenvalues.real)[::-1].round(3))

    # Project 3D -> 2D using the top 2 principal components.
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    print("\nReduced Data Shape:", X_pca.shape)
    print("Explained Variance Ratio:", pca.explained_variance_ratio_.round(3))
    print(
        "Total Variance Retained:",
        f"{pca.explained_variance_ratio_.sum():.2%}",
    )

    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.7)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("PCA: 3D Data Reduced to 2D")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
