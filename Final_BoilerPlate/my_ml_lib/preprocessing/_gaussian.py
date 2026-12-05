import numpy as np

class GaussianBasisFeatures:
    """
    Expands input features using Gaussian (RBF) basis functions.

    Parameters
    ----------
    centers : array-like of shape (n_centers, n_features)
        Centers (means) for each Gaussian.
    width : float
        Width (standard deviation) of the Gaussian kernels.
    """

    def __init__(self, centers, width):
        self.centers = np.asarray(centers)
        self.width = width

    def fit(self, X, y=None):
        """Nothing to learn — returns self."""
        return self

    def transform(self, X):
        """Compute Gaussian basis features."""
        X = np.asarray(X)
        diff = X[:, np.newaxis, :] - self.centers[np.newaxis, :, :]
        features = np.exp(-np.sum(diff**2, axis=2) / (2 * self.width**2))
        return features

    def fit_transform(self, X, y=None):
        """Fit to data, then transform it."""
        return self.fit(X, y).transform(X)


