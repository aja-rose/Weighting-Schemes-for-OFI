from __future__ import annotations

import numpy as np
from sklearn.linear_model import ElasticNet, Ridge, Lasso

from ..config import N_LEVELS
from .base import WeightingScheme


def _ols_r2(preds: np.ndarray, actuals: np.ndarray) -> float:
    ss_res = np.sum((actuals - preds) ** 2)
    ss_tot = np.sum((actuals - actuals.mean()) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


class ElasticNetWeighting(WeightingScheme):
    """
    Elastic net on all K levels, with LASSO and Ridge as
    robustness checks. Fully supervised K-parameter scheme.
    """
    name = "elastic_net"
    tier = 10
    n_params = N_LEVELS

    _ALPHA_GRID = np.array([1e-4, 1e-3, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0])
    _L1_RATIO_GRID = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

    def __init__(self, l1_ratio: float | None = None, n_levels: int = N_LEVELS):
        self._n_levels = n_levels
        self._w = np.full(n_levels, 1.0 / n_levels)
        self._fixed_l1_ratio = l1_ratio
        self.n_params = n_levels
        self.best_alpha_ = 0.1
        self.best_l1_ratio_ = 0.5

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

        l1_ratios = ([self._fixed_l1_ratio] if self._fixed_l1_ratio is not None
                     else self._L1_RATIO_GRID)

        best_r2 = -np.inf
        best_coefs = None
        best_alpha = self._ALPHA_GRID[0]
        best_l1 = l1_ratios[0]

        for alpha in self._ALPHA_GRID:
            for l1 in l1_ratios:
                try:
                    model = ElasticNet(alpha=alpha, l1_ratio=l1,
                                       max_iter=5000, fit_intercept=True)
                    model.fit(z_tr, r_tr)
                    preds = model.predict(z_val)
                    r2 = _ols_r2(preds, r_val)
                    if r2 > best_r2:
                        best_r2 = r2
                        best_coefs = model.coef_.copy()
                        best_alpha = alpha
                        best_l1 = l1
                except Exception:
                    continue

        if best_coefs is not None:
            abs_sum = np.sum(np.abs(best_coefs))
            if abs_sum > 0:
                self._w = best_coefs / abs_sum
            else:
                self._w = np.full(self._n_levels, 1.0 / self._n_levels)
        self.best_alpha_ = best_alpha
        self.best_l1_ratio_ = best_l1

    def get_weights(self) -> np.ndarray:
        return self._w


class RidgeWeighting(ElasticNetWeighting):
    """Pure L2 — shrinks toward equal contribution."""
    name = "ridge_weighting"

    def __init__(self, n_levels: int = N_LEVELS):
        super().__init__(l1_ratio=0.0, n_levels=n_levels)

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

        best_r2 = -np.inf
        best_coefs = None

        for alpha in self._ALPHA_GRID:
            try:
                model = Ridge(alpha=alpha, fit_intercept=True)
                model.fit(z_tr, r_tr)
                preds = model.predict(z_val)
                r2 = _ols_r2(preds, r_val)
                if r2 > best_r2:
                    best_r2 = r2
                    best_coefs = model.coef_.copy()
                    self.best_alpha_ = alpha
            except Exception:
                continue

        if best_coefs is not None:
            abs_sum = np.sum(np.abs(best_coefs))
            if abs_sum > 0:
                self._w = best_coefs / abs_sum
            else:
                self._w = np.full(self._n_levels, 1.0 / self._n_levels)
        self.best_l1_ratio_ = 0.0


class LASSOWeighting(ElasticNetWeighting):
    """Pure L1 — sparse level selection."""
    name = "lasso_weighting"

    def __init__(self, n_levels: int = N_LEVELS):
        super().__init__(l1_ratio=1.0, n_levels=n_levels)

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

        best_r2 = -np.inf
        best_coefs = None

        for alpha in self._ALPHA_GRID:
            try:
                model = Lasso(alpha=alpha, max_iter=5000, fit_intercept=True)
                model.fit(z_tr, r_tr)
                preds = model.predict(z_val)
                r2 = _ols_r2(preds, r_val)
                if r2 > best_r2:
                    best_r2 = r2
                    best_coefs = model.coef_.copy()
                    self.best_alpha_ = alpha
            except Exception:
                continue

        if best_coefs is not None:
            abs_sum = np.sum(np.abs(best_coefs))
            if abs_sum > 0:
                self._w = best_coefs / abs_sum
            else:
                self._w = np.full(self._n_levels, 1.0 / self._n_levels)
        self.best_l1_ratio_ = 1.0
