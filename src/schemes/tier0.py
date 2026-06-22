import numpy as np
from sklearn.decomposition import PCA

from ..config import N_LEVELS
from .base import WeightingScheme


class EqualWeight(WeightingScheme):
    name = "equal_weight"
    tier = 0
    n_params = 0

    def __init__(self, n_levels: int = N_LEVELS):
        self._w = np.full(n_levels, 1.0 / n_levels)

    def fit(self, z_ofi_j: np.ndarray, returns: np.ndarray = None,
            bid_sizes: np.ndarray = None,
            ask_sizes: np.ndarray = None) -> None:
        pass

    def get_weights(self) -> np.ndarray:
        return self._w


class PCAIntegrated(WeightingScheme):
    """
    First principal component of standardised multi-level OFI.
    Optional queue-depth normalization following Cont, Cucuringu, Zhang (2023).
    Sign convention: flip if majority of loadings are negative.
    """
    name = "pca_integrated"
    tier = 0
    n_params = 0

    def __init__(self, n_levels: int = N_LEVELS, queue_normalize: bool = False):
        self._n_levels = n_levels
        self._queue_normalize = queue_normalize
        self._w = np.full(n_levels, 1.0 / n_levels)
        self.explained_variance_ratio_ = 0.0

    def fit(self, z_ofi_j: np.ndarray, returns: np.ndarray = None,
            bid_sizes: np.ndarray = None,
            ask_sizes: np.ndarray = None) -> None:
        X = z_ofi_j.copy()

        if self._queue_normalize and bid_sizes is not None and ask_sizes is not None:
            avg_queue = (bid_sizes + ask_sizes).mean(axis=0)
            avg_queue = np.where(avg_queue > 0, avg_queue, 1.0)
            X = X / avg_queue

        valid = ~np.any(np.isnan(X), axis=1)
        X_clean = X[valid]
        if len(X_clean) < 2:
            return

        pca = PCA(n_components=1)
        pca.fit(X_clean)
        loadings = pca.components_[0]
        self.explained_variance_ratio_ = float(pca.explained_variance_ratio_[0])

        if np.sum(loadings < 0) > len(loadings) / 2:
            loadings = -loadings

        self._w = loadings / np.sum(np.abs(loadings))

    def get_weights(self) -> np.ndarray:
        return self._w
