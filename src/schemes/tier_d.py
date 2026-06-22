import numpy as np
from sklearn.cross_decomposition import PLSRegression

from ..config import N_LEVELS
from .base import WeightingScheme


class PLSWeighting(WeightingScheme):
    """
    Partial Least Squares retaining d ∈ {1, 2, 3} components.
    Supervised dimension reduction maximising covariance between
    level OFIs and returns.
    """
    name = "pls_weighting"
    tier = 2
    n_params = 1  # d

    _D_CANDIDATES = [1, 2, 3]

    def __init__(self, n_components: int = 1, n_levels: int = N_LEVELS):
        self._n_components = n_components
        self._n_levels = n_levels
        self._w = np.full(n_levels, 1.0 / n_levels)
        self._pls_model = None
        self.best_d_ = n_components
        self.n_params = n_components

    def fit(self, z_ofi_j: np.ndarray, returns: np.ndarray = None,
            bid_sizes: np.ndarray = None,
            ask_sizes: np.ndarray = None) -> None:
        if returns is None:
            return

        valid = ~(np.isnan(returns) | np.any(np.isnan(z_ofi_j), axis=1))
        z = z_ofi_j[valid]
        r = returns[valid]
        n = len(r)
        if n < 10:
            return

        n_val = max(int(n * 0.2), 5)
        n_tr = n - n_val

        z_tr, z_val = z[:n_tr], z[n_tr:]
        r_tr, r_val = r[:n_tr], r[n_tr:]

        best_d, best_r2 = 1, -np.inf
        for d in self._D_CANDIDATES:
            if d >= min(n_tr, self._n_levels):
                continue
            try:
                pls = PLSRegression(n_components=d, scale=False)
                pls.fit(z_tr, r_tr)
                preds = pls.predict(z_val).ravel()
                ss_res = np.sum((r_val - preds) ** 2)
                ss_tot = np.sum((r_val - r_val.mean()) ** 2)
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                if r2 > best_r2:
                    best_r2 = r2
                    best_d = d
            except Exception:
                continue

        self.best_d_ = best_d
        self.n_params = best_d
        self._pls_model = PLSRegression(n_components=best_d, scale=False)
        self._pls_model.fit(z, r)
        # A multi-component PLS fit still defines one scalar prediction.
        # Expose its aggregate predictive direction, not the first component.
        self._w = self._pls_model.coef_.reshape(-1).copy()
        if np.sum(np.abs(self._w)) > 0:
            self._w = self._w / np.sum(np.abs(self._w))

    def get_weights(self) -> np.ndarray:
        return self._w

    def transform(self, z_ofi_j: np.ndarray) -> np.ndarray:
        if self._pls_model is not None:
            return self._pls_model.predict(z_ofi_j).ravel()
        return z_ofi_j @ self._w
