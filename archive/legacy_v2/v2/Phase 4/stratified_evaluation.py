"""
Phase 4: Stratified evaluation — expanding-window OOS evaluation with
per-prediction metadata for stratified analysis and statistical testing.

Reuses Phase 2's OLS helpers and Phase 1's weight functions. Produces a
DataFrame with one row per (scheme, horizon, date, bin) prediction, tagged
with time-of-day, volatility quartile, and spread quartile for downstream
stratified R², Diebold-Mariano tests, and Model Confidence Set computation.
"""

import numpy as np
import pandas as pd
import sys
from pathlib import Path
from typing import Dict, List, Optional

_phase2 = str(Path(__file__).resolve().parent.parent / "Phase 2")
if _phase2 not in sys.path:
    sys.path.insert(0, _phase2)

from evaluation import (
    ols_fit, ols_predict, campbell_thompson_oos_r2,
    _weights_no_returns, _weights_with_returns,
    _HORIZON_INDEPENDENT, _HORIZON_DEPENDENT,
)

MARKET_OPEN_SEC = 34200
OPEN_END_SEC = 37800
CLOSE_START_SEC = 54000
MARKET_CLOSE_SEC = 57600


def classify_time_of_day(bin_start_sec: float) -> str:
    if bin_start_sec < OPEN_END_SEC:
        return 'open'
    elif bin_start_sec < CLOSE_START_SEC:
        return 'midday'
    else:
        return 'close'


def _is_data_dependent(code: str) -> bool:
    data_vars = ['ofi_train', 'bid_sizes_train', 'ask_sizes_train', 'returns_train']
    return any(v in code for v in data_vars)


def _exec_custom_weights(code, n_levels, ofi_train=None,
                         bid_sizes=None, ask_sizes=None, returns=None):
    import math
    namespace = {'np': np, 'numpy': np, 'math': math}
    exec(code, namespace)
    fn = namespace['compute_weights']
    kwargs = {}
    if ofi_train is not None:
        kwargs['ofi_train'] = ofi_train
    if bid_sizes is not None:
        kwargs['bid_sizes_train'] = bid_sizes
    if ask_sizes is not None:
        kwargs['ask_sizes_train'] = ask_sizes
    if returns is not None:
        kwargs['returns_train'] = returns
    try:
        return fn(n_levels, **kwargs)
    except TypeError:
        return fn(n_levels)


def compute_day_stats(
    daily_data: Dict[str, pd.DataFrame],
    min_train_days: int = 20,
) -> pd.DataFrame:
    """
    Compute per-day realized volatility and average spread for test days,
    then assign quartile labels.
    """
    sorted_dates = sorted(daily_data.keys())
    test_dates = sorted_dates[min_train_days:]

    records = []
    for date in test_dates:
        df = daily_data[date]
        rets = df['return_1'].dropna().values
        vol = float(np.var(rets)) if len(rets) > 1 else np.nan
        avg_spread = float(df['spread'].mean())
        records.append({
            'date': date,
            'realized_vol': vol,
            'day_avg_spread': avg_spread,
        })

    stats = pd.DataFrame(records)

    for col, qcol in [('realized_vol', 'vol_quartile'),
                       ('day_avg_spread', 'spread_quartile')]:
        n_unique = stats[col].nunique()
        n_bins = min(4, n_unique)
        if n_bins < 2:
            stats[qcol] = 1
        else:
            stats[qcol] = (
                pd.qcut(stats[col], n_bins, labels=False, duplicates='drop') + 1
            )

    return stats


def build_prediction_frame(
    daily_data: Dict[str, pd.DataFrame],
    scheme_specs: List[Dict],
    horizons: Optional[List[int]] = None,
    min_train_days: int = 20,
    n_levels: int = 10,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run expanding-window OOS evaluation and return a DataFrame with
    per-prediction metadata.

    Parameters
    ----------
    daily_data : {date_str: binned_DataFrame}
    scheme_specs : list of {'name', 'type' ('baseline'|'custom'), 'code' (custom only)}
    horizons, min_train_days, n_levels, verbose : evaluation params

    Returns
    -------
    DataFrame — one row per (scheme, horizon, date, bin) prediction.
    """
    if horizons is None:
        horizons = [1, 5, 10]

    sorted_dates = sorted(daily_data.keys())
    n_days = len(sorted_dates)

    if n_days < min_train_days + 1:
        raise ValueError(f"Need >= {min_train_days + 1} days, got {n_days}")

    ofi_cols = [f'OFI_{k}' for k in range(1, n_levels + 1)]
    bid_cols = [f'bid_size_{k}' for k in range(1, n_levels + 1)]
    ask_cols = [f'ask_size_{k}' for k in range(1, n_levels + 1)]

    # Pre-concatenate all days into contiguous arrays
    day_starts = [0]
    ofi_parts, bid_parts, ask_parts = [], [], []
    ret_parts = {h: [] for h in horizons}
    spread_parts, bsec_parts, mid_parts = [], [], []

    for date in sorted_dates:
        df = daily_data[date]
        ofi_parts.append(df[ofi_cols].values)
        bid_parts.append(df[bid_cols].values)
        ask_parts.append(df[ask_cols].values)
        spread_parts.append(df['spread'].values)
        bsec_parts.append(df['bin_start_sec'].values)
        mid_parts.append(df['mid_price'].values)
        for h in horizons:
            ret_parts[h].append(df[f'return_{h}'].values)
        day_starts.append(day_starts[-1] + len(df))

    all_ofi = np.vstack(ofi_parts)
    all_bid = np.vstack(bid_parts)
    all_ask = np.vstack(ask_parts)
    all_ret = {h: np.concatenate(ret_parts[h]) for h in horizons}
    all_spread = np.concatenate(spread_parts)
    all_bsec = np.concatenate(bsec_parts)
    all_mid = np.concatenate(mid_parts)
    ofi_finite = np.isfinite(all_ofi).all(axis=1)

    # Classify scheme types
    baseline_hi, baseline_hd = [], []
    custom_static, custom_dynamic = [], []

    for spec in scheme_specs:
        if spec['type'] == 'baseline':
            if spec['name'] in _HORIZON_INDEPENDENT:
                baseline_hi.append(spec['name'])
            elif spec['name'] in _HORIZON_DEPENDENT:
                baseline_hd.append(spec['name'])
        else:
            if _is_data_dependent(spec.get('code', '')):
                custom_dynamic.append(spec)
            else:
                custom_static.append(spec)

    all_names = (baseline_hi + baseline_hd
                 + [s['name'] for s in custom_static]
                 + [s['name'] for s in custom_dynamic])

    # Result collectors (lists, converted to DataFrame at end)
    cols = {
        'scheme': [], 'horizon': [], 'date': [], 'bin_idx': [],
        'actual': [], 'predicted': [], 'hist_mean': [],
        'weighted_ofi': [], 'half_spread_pct': [], 'bin_start_sec': [],
    }

    n_test = n_days - min_train_days
    for test_idx in range(min_train_days, n_days):
        test_date = sorted_dates[test_idx]
        train_end = day_starts[test_idx]
        test_start = day_starts[test_idx]
        test_end = day_starts[test_idx + 1]

        if verbose and (test_idx - min_train_days) % 25 == 0:
            progress = test_idx - min_train_days + 1
            print(f"  Day {progress}/{n_test}: {test_date}")

        ofi_tr = all_ofi[:train_end]
        bid_tr = all_bid[:train_end]
        ask_tr = all_ask[:train_end]
        fin_tr = ofi_finite[:train_end]

        ofi_te = all_ofi[test_start:test_end]
        spr_te = all_spread[test_start:test_end]
        bsc_te = all_bsec[test_start:test_end]
        mid_te = all_mid[test_start:test_end]

        ofi_clean = ofi_tr[fin_tr]
        bid_clean = bid_tr[fin_tr]
        ask_clean = ask_tr[fin_tr]

        # Horizon-independent weights (computed once per test day)
        hi_w: Dict[str, np.ndarray] = {}
        for name in baseline_hi:
            hi_w[name] = _weights_no_returns(
                name, ofi_clean, bid_clean, ask_clean, n_levels,
            )
        for spec in custom_static:
            try:
                hi_w[spec['name']] = _exec_custom_weights(
                    spec['code'], n_levels,
                )
            except Exception:
                pass

        # Half-spread percentage for test bins
        with np.errstate(divide='ignore', invalid='ignore'):
            hsp = np.where(
                (mid_te > 0) & np.isfinite(mid_te),
                (spr_te / 10000.0) / (2.0 * mid_te) * 100.0,
                np.nan,
            )

        for h in horizons:
            ret_tr = all_ret[h][:train_end]
            ret_te = all_ret[h][test_start:test_end]

            paired = fin_tr & np.isfinite(ret_tr)
            if int(paired.sum()) < 50:
                continue

            ofi_p = ofi_tr[paired]
            ret_p = ret_tr[paired]
            bid_p = bid_tr[paired]
            ask_p = ask_tr[paired]
            hist_mean = float(ret_p.mean())

            # Horizon-dependent weights
            hd_w: Dict[str, np.ndarray] = {}
            for name in baseline_hd:
                hd_w[name] = _weights_with_returns(
                    name, ofi_p, ret_p, bid_p, ask_p, n_levels,
                )
            for spec in custom_dynamic:
                try:
                    hd_w[spec['name']] = _exec_custom_weights(
                        spec['code'], n_levels,
                        ofi_p, bid_p, ask_p, ret_p,
                    )
                except Exception:
                    pass

            all_w = {**hi_w, **hd_w}

            for name in all_names:
                if name not in all_w:
                    continue
                w = all_w[name]

                wofi_tr = ofi_p @ w
                alpha, beta = ols_fit(wofi_tr, ret_p)

                wofi_te = ofi_te @ w
                preds = ols_predict(wofi_te, alpha, beta)

                valid = np.isfinite(ret_te) & np.isfinite(preds)
                vi = np.where(valid)[0]
                nv = len(vi)

                cols['scheme'].extend([name] * nv)
                cols['horizon'].extend([h] * nv)
                cols['date'].extend([test_date] * nv)
                cols['bin_idx'].extend(vi.tolist())
                cols['actual'].extend(ret_te[vi].tolist())
                cols['predicted'].extend(preds[vi].tolist())
                cols['hist_mean'].extend([hist_mean] * nv)
                cols['weighted_ofi'].extend(wofi_te[vi].tolist())
                cols['half_spread_pct'].extend(hsp[vi].tolist())
                cols['bin_start_sec'].extend(bsc_te[vi].tolist())

    pred_df = pd.DataFrame(cols)
    pred_df['time_of_day'] = pred_df['bin_start_sec'].apply(classify_time_of_day)
    return pred_df


def add_day_strata(
    pred_df: pd.DataFrame,
    daily_data: Dict[str, pd.DataFrame],
    min_train_days: int = 20,
) -> pd.DataFrame:
    """Merge day-level strata (volatility, spread quartiles) into predictions."""
    day_stats = compute_day_stats(daily_data, min_train_days)
    return pred_df.merge(
        day_stats[['date', 'vol_quartile', 'spread_quartile']],
        on='date', how='left',
    )


def compute_stratified_r2(
    pred_df: pd.DataFrame,
    strata_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute Campbell-Thompson OOS R-squared, optionally stratified.

    Parameters
    ----------
    pred_df : prediction DataFrame
    strata_col : column name to stratify by, or None for overall

    Returns
    -------
    DataFrame with columns: scheme, horizon, [stratum,] oos_r2, n_obs
    """
    group_cols = ['scheme', 'horizon']
    if strata_col:
        group_cols.append(strata_col)

    results = []
    for keys, grp in pred_df.groupby(group_cols):
        if strata_col:
            scheme, horizon, stratum = keys
        else:
            scheme, horizon = keys
            stratum = None

        a = grp['actual'].values
        p = grp['predicted'].values
        m = grp['hist_mean'].values

        r2 = campbell_thompson_oos_r2(a, p, m) if len(a) >= 10 else np.nan

        row = {'scheme': scheme, 'horizon': horizon,
               'oos_r2': float(r2), 'n_obs': len(a)}
        if strata_col:
            row['stratum'] = stratum
        results.append(row)

    return pd.DataFrame(results)
