# --- cell 1 ---
import numpy as np
from sklearn.decomposition import PCA


class MyReducer:
    """
    Implement dimensionality reduction to 10 dimensions.
    """

    def __init__(self):
        self.n_components = 10
        self.reducer = PCA(n_components=self.n_components, random_state=42)

    def fit(self, X):
        """
        Learn the reduction from training data.
        Args:
            X: Training data, shape (n_samples, n_features)
        Returns:
            self
        """
        self.reducer.fit(X)
        return self

    def transform(self, X):
        """
        Apply the learned reduction to data.
        Args:
            X: Data to transform, shape (n_samples, n_features)
        Returns:
            X_reduced: shape (n_samples, 10)
        """
        return self.reducer.transform(X)

    def fit_transform(self, X):
        """Fit and transform in one step."""
        return self.fit(X).transform(X)