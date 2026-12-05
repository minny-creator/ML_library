import os
import pandas as pd
from sklearn.model_selection import train_test_split

def load_spambase(path="data/spambase.data", test_size=0.2, random_state=42):
    """
    Load the Spambase dataset from a local .data file.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")

    data = pd.read_csv(path, header=None)
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def load_fashion_mnist(path="data/fashion_mnist.csv", test_size=0.2, random_state=42):
    """
    Load the Fashion-MNIST dataset from a local .csv file.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")

    data = pd.read_csv(path)
    y = data.iloc[:, 0].values  # Assuming first column is label
    X = data.iloc[:, 1:].values / 255.0  # Normalize pixel values

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


   