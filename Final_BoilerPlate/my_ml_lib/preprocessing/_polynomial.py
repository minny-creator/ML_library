import numpy as np
from itertools import combinations_with_replacement

class PolynomialFeatures:
    """
    Generate polynomial and interaction features.

    Parameters
    ----------
    degree : int, default=2
        The degree of the polynomial features.
    include_bias : bool, default=True
        If True, include a bias column (all 1s).
    """

    def __init__(self, degree=2, include_bias=True):
        self.degree = degree
        self.include_bias = include_bias
        self.n_input_features_ = None
        self.n_output_features_ = None
        self.powers_ = None

    def fit(self, X, y=None):
        """Learn the number of input features and prepare the combinations."""
        X = np.asarray(X)
        n_features = X.shape[1]
        comb = list(combinations_with_replacement(range(n_features), self.degree))
        self.powers_ = comb
        self.n_input_features_ = n_features
        self.n_output_features_ = len(comb) + int(self.include_bias)
        return self

    def transform(self, X):
        """Transform data to polynomial features."""
        X = np.asarray(X)
        features = []

        if self.include_bias:
            features.append(np.ones(X.shape[0]))

        for comb in self.powers_:
            features.append(np.prod(X[:, comb], axis=1))

        return np.vstack(features).T

    def fit_transform(self, X, y=None):
        """Fit to data, then transform it."""
        return self.fit(X, y).transform(X)
