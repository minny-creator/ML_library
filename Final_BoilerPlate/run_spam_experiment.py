import numpy as np
import os

# --- Boilerplate: Imports ---
# Import necessary modules from your library and standard libraries
try:
    from my_ml_lib.datasets import load_spambase, DatasetNotFoundError
    from my_ml_lib.preprocessing import StandardScaler
    from my_ml_lib.linear_models.classification import LogisticRegression
    from my_ml_lib.model_selection import KFold, train_test_split
except ImportError as e:
    print(f"Error importing library components: {e}")
    print("Please ensure your my_ml_lib structure and _init_.py files are correct.")
    exit()

# --- Boilerplate: Configuration ---
# Define constants for the experiment
DATA_FOLDER = "data/"  # Directory containing spambase.data
TEST_SIZE = 0.2        # Proportion of data to use for the final test set
RANDOM_STATE = 42      # Seed for random operations (train/test split, KFold shuffle)
N_SPLITS_CV = 5        # Number of folds for cross-validation
ALPHAS_TO_TEST = [0.01, 0.1, 1, 10, 100]  # L2 regularization strengths to test

# --- Step 1: Load Data ---
print("\n--- Step 1: Load Data ---")
try:
    X, y = load_spambase(os.path.join(DATA_FOLDER, "spambase.data"))
    print(f"Loaded Spambase dataset successfully! X shape: {X.shape}, y shape: {y.shape}")
except DatasetNotFoundError:
    print("Error: Spambase dataset not found in the specified data folder.")
    exit()

# --- Step 2: Split Data into Train and Test ---
print("\n--- Step 2: Split Data ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, shuffle=True, random_state=RANDOM_STATE
)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# --- Helper Function for Cross-Validation ---
def find_best_alpha(X_train_cv, y_train_cv, alphas, n_splits, random_state):
    """
    Performs K-Fold cross-validation to find the best alpha for Logistic Regression.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    mean_errors = []

    for alpha in alphas:
        fold_errors = []
        for train_idx, val_idx in kf.split(X_train_cv):
            X_tr, X_val = X_train_cv[train_idx], X_train_cv[val_idx]
            y_tr, y_val = y_train_cv[train_idx], y_train_cv[val_idx]

            model = LogisticRegression(alpha=alpha, max_iter=1000, tol=1e-5)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_val)
            error = np.mean(preds != y_val)
            fold_errors.append(error)

        mean_error = np.mean(fold_errors)
        mean_errors.append(mean_error)
        print(f"Alpha={alpha:<6} | Mean CV Error={mean_error:.4f}")

    best_alpha = alphas[np.argmin(mean_errors)]
    print(f"Best alpha selected: {best_alpha}\n")
    return best_alpha

# --- Step 4: Experiment with RAW Data ---
print("\n--- Step 4: Experiment - Raw Data ---")
best_alpha_raw = find_best_alpha(X_train, y_train, ALPHAS_TO_TEST, N_SPLITS_CV, RANDOM_STATE)

# --- Step 5: Train and Evaluate Final RAW Model ---
print("--- Step 5: Train & Evaluate Final Raw Model ---")
raw_model = LogisticRegression(alpha=best_alpha_raw, max_iter=1000, tol=1e-5)
raw_model.fit(X_train, y_train)

train_preds_raw = raw_model.predict(X_train)
test_preds_raw = raw_model.predict(X_test)

train_error_raw = np.mean(train_preds_raw != y_train)
test_error_raw = np.mean(test_preds_raw != y_test)
print(f"Train Error (Raw): {train_error_raw:.4f}")
print(f"Test Error  (Raw): {test_error_raw:.4f}")

# --- Step 6: Experiment with STANDARDIZED Data ---
print("\n--- Step 6: Experiment - Standardized Data ---")

# --- Step 6a: Initialize and Fit Scaler ---
scaler = StandardScaler()
scaler.fit(X_train)
X_train_std = scaler.transform(X_train)
X_test_std = scaler.transform(X_test)
print("StandardScaler fitted and data transformed successfully.")

# --- Step 6c: Find Best Alpha for Standardized Data ---
best_alpha_std = find_best_alpha(X_train_std, y_train, ALPHAS_TO_TEST, N_SPLITS_CV, RANDOM_STATE)

# --- Step 7: Train and Evaluate Final STANDARDIZED Model ---
print("--- Step 7: Train & Evaluate Final Standardized Model ---")
std_model = LogisticRegression(alpha=best_alpha_std, max_iter=1000, tol=1e-5)
std_model.fit(X_train_std, y_train)

train_preds_std = std_model.predict(X_train_std)
test_preds_std = std_model.predict(X_test_std)

train_error_std = np.mean(train_preds_std != y_train)
test_error_std = np.mean(test_preds_std != y_test)
print(f"Train Error (Standardized): {train_error_std:.4f}")
print(f"Test Error  (Standardized): {test_error_std:.4f}")

# --- Boilerplate: Report Results ---
print("\n--- Summary Results ---")
print(f"{'Preprocessing':<15} | {'Best Alpha':<10} | {'Train Error':<11} | {'Test Error':<10}")
print(f"{':------------':<15} | {'-----------:':<10} | {'------------:':<11} | {'-----------:':<10}")
print(f"{'Raw':<15} | {best_alpha_raw:<10} | {train_error_raw:<11.4f} | {test_error_raw:<10.4f}")
print(f"{'Standardized':<15} | {best_alpha_std:<10} | {train_error_std:<11.4f} | {test_error_std:<10.4f}")
