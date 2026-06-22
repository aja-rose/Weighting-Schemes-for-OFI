"""
Phase 1: Core Weighting Scheme Implementations

Seven schemes for aggregating multi-level OFI into a single scalar signal:
    OFI_w_t = sum(w_k * OFI_{t,k})

All functions return w: np.ndarray of shape (n_levels,) satisfying:
    - w[k] >= 0 for all k
    - sum(w) == 1.0
    - no NaN or Inf values

Static schemes (closed-form, no training data):
    equal_weight, inverse_level, exponential_decay

Data-dependent schemes (require training window arrays):
    volume_proportional, queue_proportional, elastic_net_learned, pca_integrated

OFI definition used throughout: OFI_k = BidSize_k - AskSize_k (snapshot queue
imbalance). This is consistent with Phase 0's data_loader.py. A stricter
Cont-Kukanov-Stoikov (2014) incremental definition is left for future work.
"""

import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import TimeSeriesSplit
from sklearn.decomposition import PCA
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Static schemes
# ---------------------------------------------------------------------------


def equal_weight(n_levels: int = 10) -> np.ndarray:
    """w_k = 1/K — naive equal-weight baseline."""
    return np.ones(n_levels) / n_levels


def inverse_level(n_levels: int = 10) -> np.ndarray:
    """
    w_k ∝ 1/k — top-of-book dominates.

    Encodes the prior that informed order flow concentrates at the best
    bid/ask, with information decaying proportionally with depth.
    """
    w = 1.0 / np.arange(1, n_levels + 1)
    return w / w.sum()


def exponential_decay(n_levels: int = 10, lam: float = 0.3) -> np.ndarray:
    """
    w_k ∝ exp(-λk) — smooth exponential decay with depth.

    λ controls how fast weight falls off. λ=0 → equal weights; large λ →
    weight concentrated at level 1. In Phase 2, λ is selected by temporal
    validation within each expanding training window.

    Parameters
    ----------
    lam : float
        Decay rate λ > 0. Default 0.3 (placeholder; tuned in Phase 2).
    """
    if lam <= 0:
        raise ValueError(f"lam must be > 0, got {lam}")
    w = np.exp(-lam * np.arange(1, n_levels + 1))
    return w / w.sum()


# ---------------------------------------------------------------------------
# Data-dependent schemes
# ---------------------------------------------------------------------------

def volume_proportional(ofi_train: np.ndarray) -> np.ndarray:
    """
    w_k ∝ V_k where V_k = mean(|OFI_k|) over the training window.

    Proxy for order arrival activity at each level: levels with higher
    absolute OFI fluctuation are more active. Level 1 typically has the
    highest activity → top-heavy weights (similar character to inverse_level).

    Note: A rigorous V_k would count order arrival volume from the LOBSTER
    message file per price level. mean(|OFI_k|) is a signal-based proxy that
    captures the same directionality (more active levels have higher |OFI|
    variance) without message-file parsing. This approximation is documented
    as a known limitation.

    Parameters
    ----------
    ofi_train : np.ndarray, shape (n_train, n_levels)
        OFI matrix from the training window (columns = levels 1..K).
    """
    if ofi_train.ndim != 2:
        raise ValueError("ofi_train must be 2D (n_train, n_levels)")
    n_levels = ofi_train.shape[1]
    mask = ~np.isnan(ofi_train).any(axis=1)
    ofi = ofi_train[mask]
    if len(ofi) == 0:
        return equal_weight(n_levels)
    v_k = np.abs(ofi).mean(axis=0)
    if v_k.sum() == 0:
        return equal_weight(n_levels)
    return v_k / v_k.sum()


def queue_proportional(
    bid_sizes_train: np.ndarray,
    ask_sizes_train: np.ndarray,
) -> np.ndarray:
    """
    w_k ∝ Q_k where Q_k = mean(bid_size_k + ask_size_k) over the training window.

    Weights by average resting queue depth. Deeper levels tend to accumulate
    larger resting queues → weights are more evenly distributed (or slightly
    bottom-heavy) compared to volume_proportional.

    This is the correct implementation of Xu et al. (2019) queue-proportional
    weighting. The Agents/ prototype incorrectly used |bid - ask| (imbalance
    magnitude); this version uses bid + ask (total resting depth).

    Parameters
    ----------
    bid_sizes_train : np.ndarray, shape (n_train, n_levels)
    ask_sizes_train : np.ndarray, shape (n_train, n_levels)
        Raw bid/ask sizes from Phase 0's data_loader (bid_size_k, ask_size_k
        columns), from the training window.
    """
    if bid_sizes_train.shape != ask_sizes_train.shape:
        raise ValueError("bid_sizes_train and ask_sizes_train must have the same shape")
    n_levels = bid_sizes_train.shape[1]
    mask = ~(np.isnan(bid_sizes_train).any(axis=1) | np.isnan(ask_sizes_train).any(axis=1))
    bids = bid_sizes_train[mask]
    asks = ask_sizes_train[mask]
    if len(bids) == 0:
        return equal_weight(n_levels)
    q_k = (bids + asks).mean(axis=0)
    if q_k.sum() == 0:
        return equal_weight(n_levels)
    return q_k / q_k.sum()


def elastic_net_learned(
    ofi_train: np.ndarray,
    returns_train: np.ndarray,
    l1_ratio: float = 0.5,
    n_alphas: int = 20,
    n_cv_splits: int = 3,
) -> Tuple[np.ndarray, float, float]:
    """
    Learned weights via Elastic Net regression (Zou & Hastie, 2005).

    Fits: r_{t+h} = α_0 + Σ β_k * OFI_{t,k} + ε with Elastic Net penalty.
    Hyperparameter alpha (regularization strength λ in the proposal) is
    selected by temporal cross-validation within the training window.

    Weights: w_k = |β_k| / Σ|β_j|. Taking absolute values ensures
    non-negativity; sign flips at deeper levels (known from the literature)
    are thus absorbed into the magnitude. Phase 2 can report raw coefficients
    alongside weights for interpretability.

    In Phase 2, l1_ratio can also be tuned via temporal CV. Set l1_ratio=1.0
    for LASSO or l1_ratio=0.0 for Ridge as robustness checks.

    Parameters
    ----------
    ofi_train : np.ndarray, shape (n_train, n_levels)
    returns_train : np.ndarray, shape (n_train,)
        Forward returns aligned with ofi_train rows.
    l1_ratio : float
        ElasticNet L1/L2 mix. 0=Ridge, 1=Lasso, 0.5=ElasticNet (default).
    n_alphas : int
        Number of regularization strengths to search over (log-spaced).
    n_cv_splits : int
        Number of temporal folds for inner cross-validation.

    Returns
    -------
    w : np.ndarray, shape (n_levels,)
    best_alpha : float  — selected regularization strength
    l1_ratio : float   — the l1_ratio used (echoed back for logging)
    """
    if ofi_train.ndim != 2:
        raise ValueError("ofi_train must be 2D (n_train, n_levels)")
    n_levels = ofi_train.shape[1]

    # Drop rows with any NaN
    mask = ~(np.isnan(ofi_train).any(axis=1) | np.isnan(returns_train))
    X = ofi_train[mask]
    y = returns_train[mask]

    if len(X) < 20:
        return equal_weight(n_levels), np.nan, l1_ratio

    # Temporal CV to select regularization strength (alpha = λ in proposal notation)
    alphas = np.logspace(-4, 1, n_alphas)
    tscv = TimeSeriesSplit(n_splits=n_cv_splits)

    best_alpha = alphas[0]
    best_r2 = -np.inf

    for alpha in alphas:
        fold_scores = []
        for train_idx, val_idx in tscv.split(X):
            if len(train_idx) < 5 or len(val_idx) < 2:
                continue
            model = ElasticNet(
                alpha=alpha, l1_ratio=l1_ratio,
                fit_intercept=True, max_iter=5000, tol=1e-4,
            )
            model.fit(X[train_idx], y[train_idx])
            score = model.score(X[val_idx], y[val_idx])
            fold_scores.append(score)
        if fold_scores:
            mean_r2 = np.mean(fold_scores)
            if mean_r2 > best_r2:
                best_r2 = mean_r2
                best_alpha = alpha

    # Refit on the full training window with the selected alpha
    final_model = ElasticNet(
        alpha=best_alpha, l1_ratio=l1_ratio,
        fit_intercept=True, max_iter=5000, tol=1e-4,
    )
    final_model.fit(X, y)

    coefs = np.abs(final_model.coef_)
    if coefs.sum() == 0:
        # All coefficients zeroed out: fall back to equal weight
        return equal_weight(n_levels), best_alpha, l1_ratio

    return coefs / coefs.sum(), best_alpha, l1_ratio


def pca_integrated(
    ofi_train: np.ndarray,
    avg_queue_k: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    PCA-integrated OFI following Cont, Cucuringu, Zhang (2023).

    Step 1 — Normalize: divide each OFI_k column by the average queue depth
             at level k (avg_queue_k). This prevents deeper levels from
             dominating variance purely due to their larger resting quantities.
             If avg_queue_k is not provided, falls back to per-level standard
             deviation normalization (unit-variance scaling).

    Step 2 — PCA: fit PCA on the normalized, mean-centered OFI matrix.

    Step 3 — Extract PC1: the first principal component's loadings become
             the raw weight vector. PC1 explains the most variance in the
             normalized OFI matrix (Cont et al. report >89% for their sample).

    Step 4 — Sign convention: PC direction is arbitrary. If the majority of
             loadings are negative, flip the sign (we expect positive weights
             since buy pressure across all levels should move price up).

    Step 5 — Normalize to sum to 1.

    Note: this differs from the Agents/ prototype which called np.abs(pc1)
    without checking sign first, potentially mixing up the direction.

    Parameters
    ----------
    ofi_train : np.ndarray, shape (n_train, n_levels)
    avg_queue_k : np.ndarray, shape (n_levels,), optional
        Average total queue depth at each level: mean(bid_size_k + ask_size_k)
        from the training window. Use queue_proportional()'s unnormalized q_k.
        If None, uses per-level OFI standard deviation as a scaling proxy.

    Returns
    -------
    w : np.ndarray, shape (n_levels,)
    explained_variance_ratio : float — fraction of variance in PC1
    """
    if ofi_train.ndim != 2:
        raise ValueError("ofi_train must be 2D (n_train, n_levels)")
    n_levels = ofi_train.shape[1]

    mask = ~np.isnan(ofi_train).any(axis=1)
    ofi = ofi_train[mask]
    if len(ofi) < 10:
        return equal_weight(n_levels), np.nan

    # Step 1: Normalize by queue depth (or std fallback)
    if avg_queue_k is not None:
        scale = np.array(avg_queue_k, dtype=float)
        scale[scale <= 0] = 1.0  # guard against zero queue
        ofi_norm = ofi / scale[np.newaxis, :]
    else:
        level_stds = ofi.std(axis=0)
        level_stds[level_stds == 0] = 1.0
        ofi_norm = ofi / level_stds[np.newaxis, :]

    # Step 2: PCA on mean-centered normalized OFI
    ofi_centered = ofi_norm - ofi_norm.mean(axis=0)
    pca = PCA(n_components=1)
    pca.fit(ofi_centered)

    # Step 3: PC1 loadings
    pc1 = pca.components_[0]
    evr = float(pca.explained_variance_ratio_[0])

    # Step 4: Sign convention — flip if majority of loadings are negative
    if (pc1 < 0).sum() > n_levels / 2:
        pc1 = -pc1

    # Step 5: Take abs for any residual negatives and normalize
    w = np.abs(pc1)
    if w.sum() == 0:
        return equal_weight(n_levels), evr

    return w / w.sum(), evr


# ---------------------------------------------------------------------------
# Convenience helper
# ---------------------------------------------------------------------------

def compute_avg_queue(bid_sizes_train: np.ndarray, ask_sizes_train: np.ndarray) -> np.ndarray:
    """
    Compute average total queue depth per level from training window data.

    Returns Q_k = mean(bid_size_k + ask_size_k) as a (n_levels,) array.
    Used as the normalizer for pca_integrated and as the weight basis for
    queue_proportional.
    """
    mask = ~(np.isnan(bid_sizes_train).any(axis=1) | np.isnan(ask_sizes_train).any(axis=1))
    q = (bid_sizes_train[mask] + ask_sizes_train[mask]).mean(axis=0)
    return q
