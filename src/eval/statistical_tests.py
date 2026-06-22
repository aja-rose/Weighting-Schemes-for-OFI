from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .approach_a import ApproachAResult


def newey_west_variance(d: np.ndarray, max_lag: int) -> float:
    """HAC variance estimator with Bartlett kernel."""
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


def diebold_mariano(errors_a: np.ndarray, errors_b: np.ndarray,
                    horizon: int = 1) -> tuple[float, float]:
    """
    DM test for equal predictive accuracy (squared loss).
    Positive DM stat means model A has higher loss (worse).
    Returns (dm_stat, two_sided_p_value).
    """
    d = errors_a ** 2 - errors_b ** 2
    d_bar = d.mean()
    T = len(d)

    max_lag = max(horizon - 1, 0)
    nw = newey_west_variance(d, max_lag)

    if nw <= 0 or not np.isfinite(nw):
        return 0.0, 1.0

    dm = d_bar / np.sqrt(nw / T)
    pv = 2.0 * (1.0 - stats.norm.cdf(abs(dm)))
    return float(dm), float(pv)


def pairwise_dm_tests(results: list[ApproachAResult],
                      alpha: float = 0.05) -> pd.DataFrame:
    """All pairwise DM tests with Bonferroni correction."""
    n = len(results)
    n_pairs = n * (n - 1) // 2
    rows = []

    for i in range(n):
        for j in range(i + 1, n):
            ra, rb = results[i], results[j]
            ea = ra.actuals - ra.predictions
            eb = rb.actuals - rb.predictions
            dm, pv = diebold_mariano(ea, eb)
            bp = min(pv * n_pairs, 1.0) if np.isfinite(pv) else np.nan
            rows.append({
                "scheme_a": ra.scheme_name,
                "scheme_b": rb.scheme_name,
                "dm_stat": dm,
                "p_value": pv,
                "bonferroni_p": bp,
                "significant": bp < alpha if np.isfinite(bp) else False,
            })

    return pd.DataFrame(rows)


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


def _block_bootstrap_indices(T: int, block_length: int,
                             rng: np.random.Generator) -> np.ndarray:
    bl = min(block_length, T)
    n_blocks = int(np.ceil(T / bl))
    starts = rng.integers(0, max(T - bl + 1, 1), size=n_blocks)
    idx = np.concatenate([np.arange(s, s + bl) for s in starts])
    return idx[:T]


def model_confidence_set(
    results: list[ApproachAResult],
    alpha: float = 0.10,
    n_bootstrap: int = 1000,
    block_length: int | None = None,
    seed: int = 42,
) -> dict:
    """
    Hansen-Lunde-Nason (2011) MCS using T_max with block-bootstrap.
    Returns {mcs_members, p_values, elimination_order}.
    """
    if block_length is None:
        block_length = 5

    rng = np.random.default_rng(seed)
    names = [r.scheme_name for r in results]

    # Build loss matrix (T x n_models) — squared errors
    T = len(results[0].actuals)
    losses = np.column_stack([
        (r.actuals - r.predictions) ** 2 for r in results
    ])

    remaining = list(range(len(results)))
    elimination_order: list[tuple[str, float]] = []

    while len(remaining) > 1:
        pv = _mcs_step(losses, remaining, n_bootstrap, block_length, rng)
        if pv > alpha:
            break
        worst = _find_worst(losses, remaining, T)
        elimination_order.append((names[worst], pv))
        remaining.remove(worst)

    p_values: dict[str, float] = {}
    prev_p = 0.0
    for name, raw_p in elimination_order:
        p_values[name] = max(raw_p, prev_p)
        prev_p = p_values[name]
    for idx in remaining:
        p_values[names[idx]] = 1.0

    mcs = [n for n in names if p_values[n] > alpha]

    return {
        "mcs_members": mcs,
        "p_values": p_values,
        "elimination_order": elimination_order,
    }


def _mcs_step(losses: np.ndarray, remaining: list[int],
              n_bootstrap: int, block_length: int,
              rng: np.random.Generator) -> float:
    T = losses.shape[0]
    m = len(remaining)
    sub = losses[:, remaining]

    pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
    D = np.column_stack([sub[:, i] - sub[:, j] for i, j in pairs])

    D_bar = D.mean(axis=0)
    nw_var = _vectorized_nw(D, 0)

    with np.errstate(divide="ignore", invalid="ignore"):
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
        nw_boot = _vectorized_nw(D_boot, 0)

        with np.errstate(divide="ignore", invalid="ignore"):
            t_boot = np.where(nw_boot > 0, D_boot_bar / np.sqrt(nw_boot / T), 0.0)
        t_boot = np.where(np.isfinite(t_boot), t_boot, 0.0)

        if float(np.max(np.abs(t_boot))) >= T_max:
            n_exceed += 1

    return n_exceed / n_bootstrap


def _find_worst(losses: np.ndarray, remaining: list[int], T: int) -> int:
    m = len(remaining)
    sub = losses[:, remaining]

    avg_loss = np.zeros(m)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            avg_loss[i] += (sub[:, i] - sub[:, j]).mean()
        avg_loss[i] /= (m - 1)

    return remaining[int(np.argmax(avg_loss))]
