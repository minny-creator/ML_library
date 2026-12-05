import numpy as np

class LogisticRegression:
    """
    L2-Regularized Logistic Regression classifier using IRLS (Newton-Raphson).
    """
    def __init__(self, alpha=0.0, max_iter=100, tol=1e-5, fit_intercept=True):
        """
        Args:
            alpha (float): L2 regularization strength.
            max_iter (int): Maximum number of iterations for IRLS.
            tol (float): Tolerance for stopping criterion (change in weights).
            fit_intercept (bool): Whether to add a bias term.
        """
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.w_ = None  # Learned weights (includes intercept if fit_intercept is True)

    def _sigmoid(self, z):
        """Numerically stable sigmoid function."""
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def fit(self, X, y):
        """
        Fit the L2-regularized logistic regression model using IRLS.

        Args:
            X (np.ndarray): Training data, shape (n_samples, n_features).
            y (np.ndarray): Target values (0 or 1), shape (n_samples,).
        """
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1, 1)
        n_samples, n_features = X.shape

        # --- Step 1 - Add intercept term (bias) ---
        if self.fit_intercept:
            X_aug = np.hstack([np.ones((n_samples, 1)), X])
            self.w_ = np.zeros((n_features + 1, 1))
        else:
            X_aug = X
            self.w_ = np.zeros((n_features, 1))

        # --- Step 2 - Regularization matrix setup ---
        reg_matrix = self.alpha * np.eye(self.w_.shape[0])
        if self.fit_intercept:
            reg_matrix[0, 0] = 0.0  # Do not regularize bias term

        # --- Step 3 - IRLS Iterations ---
        for i in range(self.max_iter):
            w_old = self.w_.copy()

            # 3a. Linear combination and predictions
            z = X_aug @ self.w_
            h = self._sigmoid(z)

            # 3b. Gradient
            gradient = X_aug.T @ (h - y) + reg_matrix @ self.w_

            # 3c. Weight matrix R (diagonal of h_i * (1 - h_i))
            r_diag = (h * (1 - h)).ravel()
            r_diag = np.maximum(r_diag, 1e-10)  # numerical stability
            R = np.diag(r_diag)

            # 3d. Hessian
            hessian = X_aug.T @ R @ X_aug + reg_matrix

            # 3e. Weight update (Newton-Raphson step)
            try:
                delta_w = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                # Fallback to pseudo-inverse if Hessian is singular
                delta_w = np.linalg.pinv(hessian) @ gradient
                print("Warning: Using pseudo-inverse due to singular Hessian.")

            self.w_ = w_old - delta_w

            # 3f. Convergence check
            weight_change = np.linalg.norm(self.w_ - w_old)
            if weight_change < self.tol:
                # print(f"Converged after {i+1} iterations.")
                break
        # else:
        #     print(f"Warning: IRLS did not converge within {self.max_iter} iterations.")

        return self

    def predict_proba(self, X):
        """
        Predict class probabilities for samples in X.

        Args:
            X (np.ndarray): Samples, shape (n_samples, n_features).

        Returns:
            np.ndarray: Predicted probabilities [P(y=0|X), P(y=1|X)], shape (n_samples, 2).
        """
        if self.w_ is None:
            raise RuntimeError("Model is not fitted yet.")

        X = np.asarray(X)
        n_samples = X.shape[0]

        # --- Step 1 - Augment X if fitting intercept ---
        if self.fit_intercept:
            X_aug = np.hstack([np.ones((n_samples, 1)), X])
        else:
            X_aug = X

        # --- Step 2 - Calculate probabilities ---
        z = X_aug @ self.w_
        prob_y1 = self._sigmoid(z).ravel()
        prob_y0 = 1.0 - prob_y1

        # --- Step 3 - Stack probabilities ---
        return np.column_stack([prob_y0, prob_y1])

    def predict(self, X):
        """
        Predict class labels (0 or 1) for samples in X.

        Args:
            X (np.ndarray): Samples, shape (n_samples, n_features).

        Returns:
            np.ndarray: Predicted class labels (0 or 1), shape (n_samples,).
        """
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)

    def score(self, X, y):
        """Returns the mean accuracy on the given test data and labels."""
        return np.mean(self.predict(X) == y)
