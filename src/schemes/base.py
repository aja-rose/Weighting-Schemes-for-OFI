from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..config import N_LEVELS

SCHEME_REGISTRY: dict[str, type["WeightingScheme"]] = {}


class WeightingScheme(ABC):
    name: str = ""
    tier: int = -1
    n_params: int = 0

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.name:
            SCHEME_REGISTRY[cls.name] = cls

    @abstractmethod
    def fit(self, z_ofi_j: np.ndarray, returns: np.ndarray = None,
            bid_sizes: np.ndarray = None,
            ask_sizes: np.ndarray = None) -> None:
        """
        Fit weights from training data.
        z_ofi_j: (T_train, K) for ONE signal type.
        """

    @abstractmethod
    def get_weights(self) -> np.ndarray:
        """Return weight vector w of shape (K,)."""

    def transform(self, z_ofi_j: np.ndarray) -> np.ndarray:
        """Apply weights: (T, K) @ (K,) -> (T,)."""
        return z_ofi_j @ self.get_weights()
