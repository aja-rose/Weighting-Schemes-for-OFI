"""
Phase 3: Data Agent — compute weighted OFI signals and evaluate new schemes.

For each approved scheme proposal:
  1. Execute compute_weights() with appropriate training data
  2. Compute weighted_OFI_t = sum(w_k * OFI_{t,k}) for all timestamps
  3. Run expanding-window OLS evaluation (same methodology as Phase 2)
  4. Return OOS R² results in the same format as Phase 2

Reuses Phase 2's OLS helpers and Campbell-Thompson R² computation.
The key difference from Phase 2 is that weight functions come from
dynamically validated code rather than hardcoded scheme imports.
"""

import numpy as np
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable

_phase2 = str(Path(__file__).resolve().parent.parent / "Phase 2")
if _phase2 not in sys.path:
    sys.path.insert(0, _phase2)

from evaluation import ols_fit, ols_predict, campbell_thompson_oos_r2
from code_validator import _build_sandbox, _TimeoutError, EXEC_TIMEOUT_SEC

import signal as _signal


def _make_weight_fn(code: str) -> Callable:
    """
    Compile a validated scheme's code into a callable weight function.

    Returns a function: (n_levels, ofi_train, bid_sizes_train,
    ask_sizes_train, returns_train) -> np.ndarray
    """
    def weight_fn(n_levels, ofi_train=None, bid_sizes_train=None,
                  ask_sizes_train=None, returns_train=None):
        sandbox = _build_sandbox(
            n_levels, ofi_train, bid_sizes_train,
            ask_sizes_train, returns_train,
        )
        exec(code, sandbox)
        fn = sandbox['compute_weights']
        kwargs = {}
        if ofi_train is not None:
            kwargs['ofi_train'] = ofi_train
        if bid_sizes_train is not None:
            kwargs['bid_sizes_train'] = bid_sizes_train
        if ask_sizes_train is not None:
            kwargs['ask_sizes_train'] = ask_sizes_train
        if returns_train is not None:
            kwargs['returns_train'] = returns_train
        try:
            return fn(n_levels, **kwargs)
        except TypeError:
            return fn(n_levels)
    return weight_fn


def _is_data_dependent(code: str) -> bool:
    """Check if the scheme code references training data variables."""
    data_vars = ['ofi_train', 'bid_sizes_train', 'ask_sizes_train', 'returns_train']
    return any(v in code for v in data_vars)


def evaluate_custom_schemes(
    daily_data: Dict[str, 'pd.DataFrame'],
    approved_schemes: List[Dict],
    horizons: List[int] = None,
    min_train_days: int = 20,
    n_levels: int = 10,
    verbose: bool = True,
) -> Dict:
    """
    Run expanding-window OOS evaluation for custom (Claude-proposed) schemes.

    Same methodology as Phase 2's expanding_window_evaluate():
    - For each test day, train on all prior days
    - Compute weights from training data
    - Fit OLS: r_{t+h} = alpha + beta * weighted_OFI
    - Predict on test day
    - Compute Campbell-Thompson OOS R²

    Parameters
    ----------
    daily_data : dict
        {date_str: binned_DataFrame} from time_aggregation.load_all_days().
    approved_schemes : list of dict
        Each has 'name', 'code' (validated), optionally 'weights' (static).
    horizons : list of int
    min_train_days : int
    n_levels : int
    verbose : bool

    Returns
    -------
    dict with keys:
        oos_r2    : {scheme_name: {h: float}}
        weights   : {scheme_name: {date: list}}
        n_test_days : int
    """
    import pandas as pd

    if horizons is None:
        horizons = [1, 5, 10]

    sorted_dates = sorted(daily_data.keys())
    n_days = len(sorted_dates)

    if n_days < min_train_days + 1:
        raise ValueError(f"Need >= {min_train_days + 1} days, got {n_days}")

    ofi_cols = [f'OFI_{k}' for k in range(1, n_levels + 1)]
    bid_cols = [f'bid_size_{k}' for k in range(1, n_levels + 1)]
    ask_cols = [f'ask_size_{k}' for k in range(1, n_levels + 1)]

    # Pre-concatenate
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

    # Build weight functions for each scheme
    scheme_fns = {}
    scheme_data_dep = {}
    for s in approved_schemes:
        name = s['name']
        code = s['code']
        scheme_fns[name] = _make_weight_fn(code)
        scheme_data_dep[name] = _is_data_dependent(code)

    scheme_names = [s['name'] for s in approved_schemes]

    predictions = {name: {h: [] for h in horizons} for name in scheme_names}
    weights_log = {name: {} for name in scheme_names}

    n_test = n_days - min_train_days
    for test_idx in range(min_train_days, n_days):
        test_date = sorted_dates[test_idx]
        train_end = day_starts[test_idx]
        test_start = day_starts[test_idx]
        test_end = day_starts[test_idx + 1]

        if verbose and (test_idx - min_train_days) % 50 == 0:
            progress = test_idx - min_train_days + 1
            print(f"  [Custom] Day {progress}/{n_test}: {test_date}")

        ofi_tr = all_ofi[:train_end]
        bid_tr = all_bid[:train_end]
        ask_tr = all_ask[:train_end]
        ofi_te = all_ofi[test_start:test_end]

        ofi_fin_tr = ofi_finite[:train_end]
        ofi_clean = ofi_tr[ofi_fin_tr]
        bid_clean = bid_tr[ofi_fin_tr]
        ask_clean = ask_tr[ofi_fin_tr]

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

            for name in scheme_names:
                try:
                    fn = scheme_fns[name]
                    if scheme_data_dep[name]:
                        w = fn(
                            n_levels,
                            ofi_train=ofi_paired,
                            bid_sizes_train=bid_paired,
                            ask_sizes_train=ask_paired,
                            returns_train=ret_paired,
                        )
                    else:
                        w = fn(n_levels)
                except Exception:
                    continue

                weights_log[name][test_date] = w.tolist()

                wofi_tr = ofi_paired @ w
                alpha, beta = ols_fit(wofi_tr, ret_paired)

                wofi_te = ofi_te @ w
                preds = ols_predict(wofi_te, alpha, beta)

                valid = np.isfinite(ret_te) & np.isfinite(preds)
                for i in np.where(valid)[0]:
                    predictions[name][h].append(
                        (float(ret_te[i]), float(preds[i]), hist_mean)
                    )

    # Compute OOS R²
    oos_r2 = {}
    for name in scheme_names:
        oos_r2[name] = {}
        for h in horizons:
            triples = predictions[name][h]
            if len(triples) < 10:
                oos_r2[name][h] = np.nan
                continue
            a = np.array([t[0] for t in triples])
            p = np.array([t[1] for t in triples])
            m = np.array([t[2] for t in triples])
            oos_r2[name][h] = float(campbell_thompson_oos_r2(a, p, m))

    return {
        'oos_r2': oos_r2,
        'weights': weights_log,
        'n_test_days': n_test,
    }


def merge_results(
    baseline_results: Dict,
    new_results: Dict,
) -> Dict:
    """
    Merge Phase 2 baseline results with new scheme results.

    Returns a combined dict with oos_r2, rankings, and weight summaries.
    """
    merged_r2 = {}

    # Baseline R² (from Phase 2 JSON)
    for scheme, h_vals in baseline_results.get('oos_r2', {}).items():
        merged_r2[scheme] = {}
        for h_str, r2 in h_vals.items():
            h = int(h_str)
            merged_r2[scheme][h] = r2 if r2 is not None else np.nan

    # New scheme R²
    for scheme, h_vals in new_results.get('oos_r2', {}).items():
        merged_r2[scheme] = {}
        for h, r2 in h_vals.items():
            merged_r2[scheme][h] = r2

    horizons = sorted(set(
        h for h_vals in merged_r2.values() for h in h_vals
    ))

    rankings = {}
    for h in horizons:
        ranked = sorted(
            [(s, merged_r2[s].get(h, np.nan)) for s in merged_r2
             if not np.isnan(merged_r2[s].get(h, np.nan))],
            key=lambda x: x[1],
            reverse=True,
        )
        rankings[str(h)] = [
            {'scheme': s, 'oos_r2': round(r2, 8)} for s, r2 in ranked
        ]

    # Weight summaries for new schemes
    weight_summaries = {}
    for scheme, dates_w in new_results.get('weights', {}).items():
        if dates_w:
            last_date = sorted(dates_w.keys())[-1]
            weight_summaries[scheme] = dates_w[last_date]

    return {
        'oos_r2': {
            s: {str(h): merged_r2[s].get(h) for h in horizons}
            for s in merged_r2
        },
        'rankings': rankings,
        'weight_summaries': weight_summaries,
        'n_baseline_schemes': len(baseline_results.get('oos_r2', {})),
        'n_new_schemes': len(new_results.get('oos_r2', {})),
    }
