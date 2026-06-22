"""
Weighting scheme definitions for multi-level OFI aggregation.

Each scheme is a callable: weights(n_levels, context=None) -> np.ndarray of shape (n_levels,)
Context dict can carry LOB data for data-dependent schemes (volume-proportional, etc.).

Schemes are registered in SCHEME_REGISTRY so the Hypothesis Agent can reference them by name.
"""

import numpy as np
from typing import Optional


def equal_weights(n_levels: int, context: Optional[dict] = None) -> np.ndarray:
    """w_k = 1/K"""
    w = np.ones(n_levels) / n_levels
    return w


def inverse_level_weights(n_levels: int, context: Optional[dict] = None) -> np.ndarray:
    """w_k ∝ 1/k — inner levels get more weight"""
    w = 1.0 / np.arange(1, n_levels + 1)
    return w / w.sum()


def exponential_decay_weights(
    n_levels: int, context: Optional[dict] = None, lam: float = 0.3
) -> np.ndarray:
    """w_k ∝ exp(-λk)"""
    if context and "lambda" in context:
        lam = context["lambda"]
    w = np.exp(-lam * np.arange(1, n_levels + 1))
    return w / w.sum()


def volume_proportional_weights(
    n_levels: int, context: Optional[dict] = None
) -> np.ndarray:
    """w_k = V_k / Σ V_j where V_k is total volume at level k"""
    if context is None or "bid_volumes" not in context:
        return equal_weights(n_levels)
    total_vol = context["bid_volumes"] + context["ask_volumes"]  # (n_levels,) for one snapshot
    w = total_vol / total_vol.sum()
    return w


def queue_proportional_weights(
    n_levels: int, context: Optional[dict] = None
) -> np.ndarray:
    """w_k = Q_k / Σ Q_j where Q_k = |bid_vol_k - ask_vol_k| (imbalance magnitude)"""
    if context is None or "bid_volumes" not in context:
        return equal_weights(n_levels)
    imbalance = np.abs(context["bid_volumes"] - context["ask_volumes"])
    total = imbalance.sum()
    if total == 0:
        return equal_weights(n_levels)
    return imbalance / total


def learned_weights(n_levels: int, context: Optional[dict] = None) -> np.ndarray:
    """
    Placeholder: uses regression coefficients from prior evaluation.
    In round 1, falls back to equal weights.
    Context should contain 'learned_coefficients' from a prior regression.
    """
    if context and "learned_coefficients" in context:
        w = np.array(context["learned_coefficients"])
        w = np.abs(w)
        if w.sum() > 0:
            return w / w.sum()
    return equal_weights(n_levels)


def pca_integrated_weights(n_levels: int, context: Optional[dict] = None) -> np.ndarray:
    """
    Placeholder: first principal component of OFI matrix.
    Context should contain 'ofi_matrix' (n_steps, n_levels) from training window.
    Falls back to equal weights if not available.
    """
    if context and "ofi_matrix" in context:
        ofi = context["ofi_matrix"]
        ofi_centered = ofi - ofi.mean(axis=0)
        cov = np.cov(ofi_centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        pc1 = eigenvectors[:, -1]
        w = np.abs(pc1)
        return w / w.sum()
    return equal_weights(n_levels)


SCHEME_REGISTRY = {
    "equal": {
        "fn": equal_weights,
        "description": "Equal weight across all levels: w_k = 1/K",
        "params": {},
    },
    "inverse_level": {
        "fn": inverse_level_weights,
        "description": "Inverse level weighting: w_k ∝ 1/k",
        "params": {},
    },
    "exponential_decay": {
        "fn": exponential_decay_weights,
        "description": "Exponential decay: w_k ∝ exp(-λk)",
        "params": {"lambda": 0.3},
    },
    "volume_proportional": {
        "fn": volume_proportional_weights,
        "description": "Weight by total volume at each level",
        "params": {},
        "requires_context": True,
    },
    "queue_proportional": {
        "fn": queue_proportional_weights,
        "description": "Weight by imbalance magnitude at each level",
        "params": {},
        "requires_context": True,
    },
    "learned": {
        "fn": learned_weights,
        "description": "Regression-learned coefficients from prior iteration",
        "params": {},
        "requires_context": True,
    },
    "pca_integrated": {
        "fn": pca_integrated_weights,
        "description": "First PC of OFI matrix as weights",
        "params": {},
        "requires_context": True,
    },
}


def compute_weighted_ofi(
    ofi: np.ndarray,
    scheme_name: str,
    context: Optional[dict] = None,
) -> np.ndarray:
    """
    Compute weighted OFI signal: sum(w_k * OFI_k) for each time step.

    For data-dependent schemes (volume/queue), context must include
    per-snapshot LOB data. This function handles both static and
    time-varying weights.

    Returns (n_steps,) array.
    """
    n_steps, n_levels = ofi.shape
    scheme = SCHEME_REGISTRY[scheme_name]
    fn = scheme["fn"]

    if scheme.get("requires_context") and context is not None:
        # Time-varying weights: compute per snapshot
        weighted = np.zeros(n_steps)
        for t in range(n_steps):
            ctx_t = {}
            if "bid_volumes" in context:
                ctx_t["bid_volumes"] = context["bid_volumes"][t]
                ctx_t["ask_volumes"] = context["ask_volumes"][t]
            if "ofi_matrix" in context:
                ctx_t["ofi_matrix"] = context["ofi_matrix"]
            if "learned_coefficients" in context:
                ctx_t["learned_coefficients"] = context["learned_coefficients"]
            # Merge any extra params
            if scheme["params"]:
                ctx_t.update(scheme["params"])
            w = fn(n_levels, ctx_t)
            weighted[t] = ofi[t] @ w
        return weighted
    else:
        ctx = dict(scheme["params"])
        if context:
            ctx.update(context)
        w = fn(n_levels, ctx if ctx else None)
        return ofi @ w


def scheme_to_json(scheme_name: str, extra_params: Optional[dict] = None) -> dict:
    """Serialize a scheme for inter-agent communication."""
    entry = SCHEME_REGISTRY[scheme_name]
    result = {
        "name": scheme_name,
        "description": entry["description"],
        "params": {**entry["params"], **(extra_params or {})},
    }
    return result


def all_schemes_json() -> list[dict]:
    """Return all standard schemes as JSON-serializable list."""
    return [scheme_to_json(name) for name in SCHEME_REGISTRY]
