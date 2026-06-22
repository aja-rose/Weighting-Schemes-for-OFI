from __future__ import annotations

import numpy as np


def ols_fit(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Univariate OLS: y = alpha + beta * X. Returns (alpha, beta)."""
    n = len(X)
    if n < 2:
        return 0.0, 0.0
    X_aug = np.column_stack([np.ones(n), X])
    coefs, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    return float(coefs[0]), float(coefs[1])


def ols_predict(X: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Univariate prediction: alpha + beta * X."""
    return alpha + beta * X


def ols_fit_multi(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Multivariate OLS: y = X_aug @ beta where X_aug has prepended
    intercept column. X shape (n, p). Returns beta shape (p+1,).
    """
    n = X.shape[0]
    if n < 2:
        return np.zeros(X.shape[1] + 1)
    X_aug = np.column_stack([np.ones(n), X])
    coefs, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    return coefs


def ols_predict_multi(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Multivariate prediction: prepend ones column, compute X_aug @ beta."""
    X_aug = np.column_stack([np.ones(X.shape[0]), X])
    return X_aug @ beta
