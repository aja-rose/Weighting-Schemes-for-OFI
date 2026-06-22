import numpy as np

from ..config import N_LEVELS
from .base import WeightingScheme


def _prediction_r2(y: np.ndarray, predictions: np.ndarray) -> float:
    """R² for fixed predictions on a held-out subsection."""
    if len(y) < 3:
        return -np.inf
    ss_res = np.sum((y - predictions) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


class PowerLawDecay(WeightingScheme):
    """w_k ∝ k^(-α), tune α > 0 via temporal validation."""
    name = "power_law_decay"
    tier = 1
    n_params = 1

    _ALPHA_GRID = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0])

    def __init__(self, n_levels: int = N_LEVELS):
        self._n_levels = n_levels
        self._w = np.full(n_levels, 1.0 / n_levels)
        self.alpha_ = 1.0

    @staticmethod
    def _weights_for_alpha(alpha: float, K: int) -> np.ndarray:
        levels = np.arange(1, K + 1, dtype=float)
        raw = levels ** (-alpha)
        return raw / raw.sum()

    def fit(self, z_ofi_j: np.ndarray, returns: np.ndarray = None,
            bid_sizes: np.ndarray = None,
            ask_sizes: np.ndarray = None) -> None:
        if returns is None:
            self._w = self._weights_for_alpha(1.0, self._n_levels)
            self.alpha_ = 1.0
            return

        valid = ~(np.isnan(returns) | np.any(np.isnan(z_ofi_j), axis=1))
        z = z_ofi_j[valid]
        r = returns[valid]
        n = len(r)
        if n < 10:
            self._w = self._weights_for_alpha(1.0, self._n_levels)
            self.alpha_ = 1.0
            return

        # Temporal validation: train on first 80%, validate on last 20%
        n_val = max(int(n * 0.2), 5)
        n_tr = n - n_val

        best_alpha, best_r2 = 1.0, -np.inf
        for alpha in self._ALPHA_GRID:
            w = self._weights_for_alpha(alpha, self._n_levels)
            signal_tr = z[:n_tr] @ w
            r_tr = r[:n_tr]

            X_aug = np.column_stack([np.ones(n_tr), signal_tr])
            coefs, _, _, _ = np.linalg.lstsq(X_aug, r_tr, rcond=None)

            signal_val = z[n_tr:] @ w
            preds_val = coefs[0] + coefs[1] * signal_val
            r2 = _prediction_r2(r[n_tr:], preds_val)
            if r2 > best_r2:
                best_r2 = r2
                best_alpha = alpha

        self.alpha_ = best_alpha
        self._w = self._weights_for_alpha(best_alpha, self._n_levels)

    def get_weights(self) -> np.ndarray:
        return self._w


class ExponentialDecay(WeightingScheme):
    """w_k ∝ exp(-λk), tune λ > 0 via temporal validation."""
    name = "exponential_decay"
    tier = 1
    n_params = 1

    _LAMBDA_GRID = np.array([
        0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0,
    ])

    def __init__(self, n_levels: int = N_LEVELS):
        self._n_levels = n_levels
        self._w = np.full(n_levels, 1.0 / n_levels)
        self.lambda_ = 0.5

    @staticmethod
    def _weights_for_lambda(lam: float, K: int) -> np.ndarray:
        levels = np.arange(1, K + 1, dtype=float)
        raw = np.exp(-lam * levels)
        return raw / raw.sum()

    def fit(self, z_ofi_j: np.ndarray, returns: np.ndarray = None,
            bid_sizes: np.ndarray = None,
            ask_sizes: np.ndarray = None) -> None:
        if returns is None:
            self._w = self._weights_for_lambda(0.5, self._n_levels)
            self.lambda_ = 0.5
            return

        valid = ~(np.isnan(returns) | np.any(np.isnan(z_ofi_j), axis=1))
        z = z_ofi_j[valid]
        r = returns[valid]
        n = len(r)
        if n < 10:
            self._w = self._weights_for_lambda(0.5, self._n_levels)
            self.lambda_ = 0.5
            return

        n_val = max(int(n * 0.2), 5)
        n_tr = n - n_val

        best_lam, best_r2 = 0.5, -np.inf
        for lam in self._LAMBDA_GRID:
            w = self._weights_for_lambda(lam, self._n_levels)
            signal_tr = z[:n_tr] @ w
            r_tr = r[:n_tr]

            X_aug = np.column_stack([np.ones(n_tr), signal_tr])
            coefs, _, _, _ = np.linalg.lstsq(X_aug, r_tr, rcond=None)

            signal_val = z[n_tr:] @ w
            preds_val = coefs[0] + coefs[1] * signal_val
            r2 = _prediction_r2(r[n_tr:], preds_val)
            if r2 > best_r2:
                best_r2 = r2
                best_lam = lam

        self.lambda_ = best_lam
        self._w = self._weights_for_lambda(best_lam, self._n_levels)

    def get_weights(self) -> np.ndarray:
        return self._w


class VolumeProportional(WeightingScheme):
    """w_k = V_k / ΣV_j where V_k = mean(|OFI_k|) over training window."""
    name = "volume_proportional"
    tier = 1
    n_params = 0

    def __init__(self, n_levels: int = N_LEVELS):
        self._n_levels = n_levels
        self._w = np.full(n_levels, 1.0 / n_levels)

    def fit(self, z_ofi_j: np.ndarray, returns: np.ndarray = None,
            bid_sizes: np.ndarray = None,
            ask_sizes: np.ndarray = None) -> None:
        vol = np.nanmean(np.abs(z_ofi_j), axis=0)
        total = vol.sum()
        if total > 0:
            self._w = vol / total
        else:
            self._w = np.full(self._n_levels, 1.0 / self._n_levels)

    def get_weights(self) -> np.ndarray:
        return self._w


class QueueProportional(WeightingScheme):
    """w_k = Q_k / ΣQ_j where Q_k = mean(bid_size_k + ask_size_k)."""
    name = "queue_proportional"
    tier = 1
    n_params = 0

    def __init__(self, n_levels: int = N_LEVELS):
        self._n_levels = n_levels
        self._w = np.full(n_levels, 1.0 / n_levels)

    def fit(self, z_ofi_j: np.ndarray, returns: np.ndarray = None,
            bid_sizes: np.ndarray = None,
            ask_sizes: np.ndarray = None) -> None:
        if bid_sizes is None or ask_sizes is None:
            return
        avg_queue = np.nanmean(bid_sizes + ask_sizes, axis=0)
        total = avg_queue.sum()
        if total > 0:
            self._w = avg_queue / total
        else:
            self._w = np.full(self._n_levels, 1.0 / self._n_levels)

    def get_weights(self) -> np.ndarray:
        return self._w
