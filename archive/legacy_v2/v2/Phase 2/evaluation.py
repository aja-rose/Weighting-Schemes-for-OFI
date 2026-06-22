"""
Phase 2: Expanding-window out-of-sample evaluation framework.

Evaluates weighting schemes from Phase 1 using expanding-window OLS:
    r_{t+h} = alpha + beta * weighted_OFI_t + epsilon

For each test day d (d >= min_train_days):
  1. Training data: all 1-min bins from days 1..d-1
  2. Compute weights from training data (scheme-specific)
  3. Aggregate OFI: weighted_OFI = ofi @ w
  4. Fit OLS on training data
  5. Predict test day d returns
  6. Collect (actual, prediction, historical_mean) triples

Primary metric: Campbell-Thompson (2008) out-of-sample R-squared.
"""

import numpy as np
import pandas as pd
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

_phase1 = str(Path(__file__).resolve().parent.parent / "Phase 1")
if _phase1 not in sys.path:
    sys.path.insert(0, _phase1)

from schemes import (
    equal_weight, inverse_level, exponential_decay,
    volume_proportional, queue_proportional,
    elastic_net_learned, pca_integrated, compute_avg_queue,
)


ALL_SCHEMES = [
    'equal_weight',
    'inverse_level',
    'exponential_decay',
    'volume_proportional',
    'queue_proportional',
    'elastic_net_learned',
    'pca_integrated',
]

_HORIZON_INDEPENDENT = {
    'equal_weight', 'inverse_level',
    'volume_proportional', 'queue_proportional', 'pca_integrated',
}
_HORIZON_DEPENDENT = {'exponential_decay', 'elastic_net_learned'}


# ---------------------------------------------------------------------------
# OLS helpers
# ---------------------------------------------------------------------------

def ols_fit(X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Fit y = alpha + beta * X via least squares. Returns (alpha, beta)."""
    n = len(X)
    if n < 2:
        return 0.0, 0.0
    X_aug = np.column_stack([np.ones(n), X])
    coefs, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    return float(coefs[0]), float(coefs[1])


def ols_predict(X: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return alpha + beta * X


# ---------------------------------------------------------------------------
# Out-of-sample R-squared
# ---------------------------------------------------------------------------

def campbell_thompson_oos_r2(
    actuals: np.ndarray,
    predictions: np.ndarray,
    historical_means: np.ndarray,
) -> float:
    """
    Campbell-Thompson (2008) OOS R-squared.

    R2_OOS = 1 - SS_model / SS_null

    where SS_null uses the expanding historical mean from training data
    (computed at each time step, not the ex-post OOS mean).
    """
    ss_model = np.sum((actuals - predictions) ** 2)
    ss_null = np.sum((actuals - historical_means) ** 2)
    if ss_null == 0:
        return np.nan
    return 1.0 - ss_model / ss_null


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------

def tune_lambda(
    ofi_train: np.ndarray,
    returns_train: np.ndarray,
    n_levels: int = 10,
    lambda_grid: Optional[np.ndarray] = None,
    val_fraction: float = 0.2,
) -> float:
    """
    Tune exponential-decay lambda via temporal validation within the
    training window: train on the earlier portion, validate on the
    most recent portion.
    """
    if lambda_grid is None:
        lambda_grid = np.array([
            0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0,
        ])

    n = len(ofi_train)
    n_val = max(int(n * val_fraction), 10)
    n_tr = n - n_val

    if n_tr < 50:
        return 0.3

    best_lam = 0.3
    best_r2 = -np.inf

    for lam in lambda_grid:
        w = exponential_decay(n_levels, lam)
        weighted = ofi_train @ w

        X_tr, y_tr = weighted[:n_tr], returns_train[:n_tr]
        X_val, y_val = weighted[n_tr:], returns_train[n_tr:]

        mask_tr = np.isfinite(X_tr) & np.isfinite(y_tr)
        mask_val = np.isfinite(X_val) & np.isfinite(y_val)

        if mask_tr.sum() < 20 or mask_val.sum() < 5:
            continue

        alpha, beta = ols_fit(X_tr[mask_tr], y_tr[mask_tr])
        pred = ols_predict(X_val[mask_val], alpha, beta)
        actual = y_val[mask_val]

        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - actual.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else -np.inf

        if r2 > best_r2:
            best_r2 = r2
            best_lam = lam

    return float(best_lam)


# ---------------------------------------------------------------------------
# Weight computation dispatchers
# ---------------------------------------------------------------------------

def _weights_no_returns(
    scheme: str,
    ofi: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    n_levels: int,
) -> np.ndarray:
    if scheme == 'equal_weight':
        return equal_weight(n_levels)
    if scheme == 'inverse_level':
        return inverse_level(n_levels)
    if scheme == 'volume_proportional':
        return volume_proportional(ofi)
    if scheme == 'queue_proportional':
        return queue_proportional(bid, ask)
    if scheme == 'pca_integrated':
        avg_q = compute_avg_queue(bid, ask)
        w, _ = pca_integrated(ofi, avg_queue_k=avg_q)
        return w
    raise ValueError(scheme)


def _weights_with_returns(
    scheme: str,
    ofi: np.ndarray,
    returns: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    n_levels: int,
) -> np.ndarray:
    if scheme == 'exponential_decay':
        lam = tune_lambda(ofi, returns, n_levels)
        return exponential_decay(n_levels, lam)
    if scheme == 'elastic_net_learned':
        w, _, _ = elastic_net_learned(ofi, returns)
        return w
    raise ValueError(scheme)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def expanding_window_evaluate(
    daily_data: Dict[str, 'pd.DataFrame'],
    schemes: List[str] = None,
    horizons: List[int] = None,
    min_train_days: int = 20,
    n_levels: int = 10,
    verbose: bool = True,
) -> Dict:
    """
    Expanding-window out-of-sample evaluation.

    Parameters
    ----------
    daily_data : dict
        {date_str: binned_DataFrame} from time_aggregation.load_all_days().
    schemes : list of str
        Schemes to evaluate (default: all 7).
    horizons : list of int
        Forecast horizons in minutes (default: [1, 5, 10]).
    min_train_days : int
        Minimum training days before first OOS prediction.
    n_levels : int
    verbose : bool

    Returns
    -------
    dict with keys:
        oos_r2       : {scheme: {h: float}}
        predictions  : {scheme: {h: [(actual, pred, hist_mean), ...]}}
        weights      : {scheme: {date: ndarray}} — logged for horizon-
                       independent schemes; for horizon-dependent schemes,
                       logs the weights from the last horizon processed.
        n_test_days  : int
        dates        : list of str (all dates in order)
    """
    if schemes is None:
        schemes = list(ALL_SCHEMES)
    if horizons is None:
        horizons = [1, 5, 10]

    sorted_dates = sorted(daily_data.keys())
    n_days = len(sorted_dates)

    if n_days < min_train_days + 1:
        raise ValueError(
            f"Need >= {min_train_days + 1} days, got {n_days}"
        )

    ofi_cols = [f'OFI_{k}' for k in range(1, n_levels + 1)]
    bid_cols = [f'bid_size_{k}' for k in range(1, n_levels + 1)]
    ask_cols = [f'ask_size_{k}' for k in range(1, n_levels + 1)]

    # --- Pre-concatenate all data for efficient slicing -----------------
    day_starts = [0]
    ofi_parts, bid_parts, ask_parts = [], [], []
    ret_parts = {h: [] for h in horizons}

    for date in sorted_dates:
        df = daily_data[date]
        ofi_parts.append(df[ofi_cols].values)
        bid_parts.append(df[bid_cols].values)
        ask_parts.append(df[ask_cols].values)
        for h in horizons:
            ret_parts[h].append(df[f'return_{h}'].values)
        day_starts.append(day_starts[-1] + len(df))

    all_ofi = np.vstack(ofi_parts)
    all_bid = np.vstack(bid_parts)
    all_ask = np.vstack(ask_parts)
    all_ret = {h: np.concatenate(ret_parts[h]) for h in horizons}
    ofi_finite = np.isfinite(all_ofi).all(axis=1)

    # --- Result containers ----------------------------------------------
    predictions = {s: {h: [] for h in horizons} for s in schemes}
    weights_log = {s: {} for s in schemes}

    hi_schemes = [s for s in schemes if s in _HORIZON_INDEPENDENT]
    hd_schemes = [s for s in schemes if s in _HORIZON_DEPENDENT]

    # --- Expanding window loop ------------------------------------------
    n_test = n_days - min_train_days
    for test_idx in range(min_train_days, n_days):
        test_date = sorted_dates[test_idx]
        train_end = day_starts[test_idx]
        test_start = day_starts[test_idx]
        test_end = day_starts[test_idx + 1]

        if verbose and (test_idx - min_train_days) % 25 == 0:
            progress = test_idx - min_train_days + 1
            print(
                f"  Day {progress}/{n_test}: {test_date} "
                f"(train={train_end} bins)"
            )

        # Training arrays
        ofi_tr = all_ofi[:train_end]
        bid_tr = all_bid[:train_end]
        ask_tr = all_ask[:train_end]
        ofi_fin_tr = ofi_finite[:train_end]

        # Test arrays
        ofi_te = all_ofi[test_start:test_end]

        # --- Horizon-independent weights (compute once per test day) ----
        ofi_clean = ofi_tr[ofi_fin_tr]
        bid_clean = bid_tr[ofi_fin_tr]
        ask_clean = ask_tr[ofi_fin_tr]

        hi_weights = {}
        for scheme in hi_schemes:
            w = _weights_no_returns(
                scheme, ofi_clean, bid_clean, ask_clean, n_levels,
            )
            hi_weights[scheme] = w
            weights_log[scheme][test_date] = w

        # --- Per-horizon evaluation -------------------------------------
        for h in horizons:
            ret_tr = all_ret[h][:train_end]
            ret_te = all_ret[h][test_start:test_end]

            paired_valid = ofi_fin_tr & np.isfinite(ret_tr)
            n_paired = int(paired_valid.sum())
            if n_paired < 50:
                continue

            ofi_paired = ofi_tr[paired_valid]
            ret_paired = ret_tr[paired_valid]
            bid_paired = bid_tr[paired_valid]
            ask_paired = ask_tr[paired_valid]
            hist_mean = float(ret_paired.mean())

            # Horizon-dependent weights
            hd_weights = {}
            for scheme in hd_schemes:
                w = _weights_with_returns(
                    scheme, ofi_paired, ret_paired,
                    bid_paired, ask_paired, n_levels,
                )
                hd_weights[scheme] = w
                weights_log[scheme][test_date] = w

            all_w = {**hi_weights, **hd_weights}

            # OLS fit + predict for each scheme
            for scheme in schemes:
                w = all_w[scheme]
                wofi_tr = ofi_paired @ w
                alpha, beta = ols_fit(wofi_tr, ret_paired)

                wofi_te = ofi_te @ w
                preds = ols_predict(wofi_te, alpha, beta)

                valid = np.isfinite(ret_te) & np.isfinite(preds)
                for i in np.where(valid)[0]:
                    predictions[scheme][h].append(
                        (float(ret_te[i]), float(preds[i]), hist_mean)
                    )

    # --- Compute OOS R-squared ------------------------------------------
    oos_r2 = {}
    for scheme in schemes:
        oos_r2[scheme] = {}
        for h in horizons:
            triples = predictions[scheme][h]
            if len(triples) < 10:
                oos_r2[scheme][h] = np.nan
                continue
            a = np.array([t[0] for t in triples])
            p = np.array([t[1] for t in triples])
            m = np.array([t[2] for t in triples])
            oos_r2[scheme][h] = campbell_thompson_oos_r2(a, p, m)

    return {
        'oos_r2': oos_r2,
        'predictions': predictions,
        'weights': weights_log,
        'n_test_days': n_test,
        'dates': sorted_dates,
    }


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_results_table(results: Dict) -> None:
    """Print a formatted OOS R-squared table with rankings."""
    oos_r2 = results['oos_r2']
    schemes = list(oos_r2.keys())
    horizons = sorted(next(iter(oos_r2.values())).keys())

    header = f"{'Scheme':<25}" + "".join(
        f"{'h=' + str(h) + ' min':>14}" for h in horizons
    )
    print(header)
    print("-" * len(header))

    for scheme in schemes:
        row = f"{scheme:<25}"
        for h in horizons:
            val = oos_r2[scheme][h]
            if np.isnan(val):
                row += f"{'N/A':>14}"
            else:
                row += f"{val:>14.6f}"
        print(row)

    print(f"\nRankings (by OOS R-squared, descending):")
    for h in horizons:
        ranked = sorted(
            [(s, oos_r2[s][h]) for s in schemes
             if not np.isnan(oos_r2[s][h])],
            key=lambda x: x[1],
            reverse=True,
        )
        entries = ", ".join(f"{s} ({r2:.6f})" for s, r2 in ranked)
        print(f"  h={h} min: {entries}")
