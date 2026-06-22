"""
Phase 4: Statistical tests — Diebold-Mariano pairwise tests and
Hansen-Lunde-Nason (2011) Model Confidence Set.

DM tests use Newey-West HAC variance with lag = h-1 (h-step forecasts
have overlap-induced autocorrelation). MCS uses block-bootstrap p-values
with the T_max statistic.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Newey-West HAC variance
# ---------------------------------------------------------------------------

def newey_west_variance(d: np.ndarray, max_lag: int) -> float:
    """
    Newey-West heteroskedasticity-and-autocorrelation-consistent variance
    estimator with Bartlett kernel.
    """
    T = len(d)
    d_c = d - d.mean()

    gamma_0 = float(np.sum(d_c ** 2) / T)
    nw = gamma_0

    for j in range(1, max_lag + 1):
        if j >= T:
            break
        weight = 1.0 - j / (max_lag + 1)
        gamma_j = float(np.sum(d_c[j:] * d_c[:-j]) / T)
        nw += 2 * weight * gamma_j

    return nw


def _vectorized_nw(D: np.ndarray, max_lag: int) -> np.ndarray:
    """Vectorized Newey-West for each column of D (T x n_cols)."""
    T = D.shape[0]
    D_c = D - D.mean(axis=0)

    gamma_0 = (D_c ** 2).sum(axis=0) / T
    nw = gamma_0.copy()

    for j in range(1, max_lag + 1):
        if j >= T:
            break
        weight = 1.0 - j / (max_lag + 1)
        gamma_j = (D_c[j:] * D_c[:-j]).sum(axis=0) / T
        nw += 2 * weight * gamma_j

    return nw


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------

def diebold_mariano(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    horizon: int = 1,
) -> Tuple[float, float]:
    """
    Diebold-Mariano test for equal predictive accuracy (squared loss).

    H0: E[L(e_A) - L(e_B)] = 0
    Positive DM stat means model A has higher squared loss (worse).

    Parameters
    ----------
    errors_a, errors_b : forecast errors (actual - predicted) for each model
    horizon : forecast horizon (HAC lag = max(h-1, 0))

    Returns
    -------
    (dm_stat, two_sided_p_value)
    """
    T = len(errors_a)
    d = errors_a ** 2 - errors_b ** 2
    d_bar = d.mean()

    max_lag = max(horizon - 1, 0)
    nw = newey_west_variance(d, max_lag)

    if nw <= 0 or not np.isfinite(nw):
        return 0.0, 1.0

    dm = d_bar / np.sqrt(nw / T)
    pv = 2.0 * (1.0 - stats.norm.cdf(abs(dm)))
    return float(dm), float(pv)


def pairwise_dm_tests(
    pred_df: pd.DataFrame,
    horizon: int,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    All pairwise DM tests for schemes at a given horizon.

    Predictions are aligned on (date, bin_idx); rows missing for any
    scheme are dropped.  Bonferroni correction for n*(n-1)/2 comparisons.
    """
    sub = pred_df[pred_df['horizon'] == horizon]
    schemes = sorted(sub['scheme'].unique())

    pivot = sub.pivot_table(
        index=['date', 'bin_idx'],
        columns='scheme',
        values=['actual', 'predicted'],
        aggfunc='first',
    ).dropna()

    actuals = pivot['actual'].iloc[:, 0].values
    n_pairs = len(schemes) * (len(schemes) - 1) // 2

    rows = []
    for i in range(len(schemes)):
        for j in range(i + 1, len(schemes)):
            sa, sb = schemes[i], schemes[j]
            ea = actuals - pivot['predicted'][sa].values
            eb = actuals - pivot['predicted'][sb].values
            dm, pv = diebold_mariano(ea, eb, horizon)
            bp = min(pv * n_pairs, 1.0) if np.isfinite(pv) else np.nan
            rows.append({
                'scheme_a': sa,
                'scheme_b': sb,
                'dm_stat': dm,
                'p_value': pv,
                'bonferroni_p': bp,
                'significant': bp < alpha if np.isfinite(bp) else False,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Block bootstrap helper
# ---------------------------------------------------------------------------

def _block_bootstrap_indices(
    T: int, block_length: int, rng: np.random.Generator,
) -> np.ndarray:
    bl = min(block_length, T)
    n_blocks = int(np.ceil(T / bl))
    starts = rng.integers(0, max(T - bl + 1, 1), size=n_blocks)
    idx = np.concatenate([np.arange(s, s + bl) for s in starts])
    return idx[:T]


# ---------------------------------------------------------------------------
# Model Confidence Set (Hansen-Lunde-Nason 2011)
# ---------------------------------------------------------------------------

def model_confidence_set(
    pred_df: pd.DataFrame,
    horizon: int,
    alpha: float = 0.10,
    n_bootstrap: int = 1000,
    block_length: Optional[int] = None,
    seed: int = 42,
) -> Dict:
    """
    Hansen-Lunde-Nason (2011) Model Confidence Set using the T_max
    statistic with block-bootstrap p-values.

    Returns
    -------
    dict with keys:
        mcs_members       : list of scheme names in the MCS
        p_values          : {scheme: monotonised MCS p-value}
        elimination_order : [(scheme, raw_p), ...] in removal order
        alpha             : significance level used
    """
    if block_length is None:
        block_length = max(2 * horizon, 5)

    rng = np.random.default_rng(seed)

    sub = pred_df[pred_df['horizon'] == horizon]
    schemes = sorted(sub['scheme'].unique())

    pivot = sub.pivot_table(
        index=['date', 'bin_idx'],
        columns='scheme',
        values=['actual', 'predicted'],
        aggfunc='first',
    ).dropna()

    T = len(pivot)
    actuals = pivot['actual'].iloc[:, 0].values

    losses = np.column_stack([
        (actuals - pivot['predicted'][s].values) ** 2 for s in schemes
    ])

    remaining = list(range(len(schemes)))
    elimination_order: List[Tuple[str, float]] = []
    max_lag = max(horizon - 1, 0)

    while len(remaining) > 1:
        p_value = _mcs_step(
            losses, remaining, max_lag, n_bootstrap, block_length, rng,
        )

        if p_value > alpha:
            break

        worst = _find_worst(losses, remaining, max_lag, T)
        elimination_order.append((schemes[worst], p_value))
        remaining.remove(worst)

    # Assign monotonised p-values
    p_values: Dict[str, float] = {}
    prev_p = 0.0
    for name, raw_p in elimination_order:
        p_values[name] = max(raw_p, prev_p)
        prev_p = p_values[name]
    for idx in remaining:
        p_values[schemes[idx]] = 1.0

    mcs = [s for s in schemes if p_values[s] > alpha]

    return {
        'mcs_members': mcs,
        'p_values': p_values,
        'elimination_order': elimination_order,
        'alpha': alpha,
    }


def _mcs_step(
    losses: np.ndarray,
    remaining: List[int],
    max_lag: int,
    n_bootstrap: int,
    block_length: int,
    rng: np.random.Generator,
) -> float:
    """Compute bootstrap p-value for T_max on the current model set."""
    T = losses.shape[0]
    m = len(remaining)
    sub = losses[:, remaining]

    # Build pairwise differential matrix (T x n_pairs)
    pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
    n_pairs = len(pairs)
    D = np.column_stack([sub[:, i] - sub[:, j] for i, j in pairs])

    D_bar = D.mean(axis=0)
    nw_var = _vectorized_nw(D, max_lag)

    with np.errstate(divide='ignore', invalid='ignore'):
        t_stats = np.where(nw_var > 0, D_bar / np.sqrt(nw_var / T), 0.0)
    t_stats = np.where(np.isfinite(t_stats), t_stats, 0.0)
    T_max = float(np.max(np.abs(t_stats)))

    if T_max == 0.0:
        return 1.0

    D_centered = D - D_bar
    n_exceed = 0

    for _ in range(n_bootstrap):
        idx = _block_bootstrap_indices(T, block_length, rng)
        D_boot = D_centered[idx]
        D_boot_bar = D_boot.mean(axis=0)
        nw_boot = _vectorized_nw(D_boot, max_lag)

        with np.errstate(divide='ignore', invalid='ignore'):
            t_boot = np.where(
                nw_boot > 0,
                D_boot_bar / np.sqrt(nw_boot / T),
                0.0,
            )
        t_boot = np.where(np.isfinite(t_boot), t_boot, 0.0)
        T_max_boot = float(np.max(np.abs(t_boot)))

        if T_max_boot >= T_max:
            n_exceed += 1

    return n_exceed / n_bootstrap


def _find_worst(
    losses: np.ndarray,
    remaining: List[int],
    max_lag: int,
    T: int,
) -> int:
    """Return the index (in the full scheme list) of the worst model."""
    m = len(remaining)
    sub = losses[:, remaining]

    avg_loss = np.zeros(m)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            avg_loss[i] += (sub[:, i] - sub[:, j]).mean()
        avg_loss[i] /= (m - 1)

    worst_local = int(np.argmax(avg_loss))
    return remaining[worst_local]
