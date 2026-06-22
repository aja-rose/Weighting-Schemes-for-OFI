from __future__ import annotations

import numpy as np
import pandas as pd
from copy import deepcopy

from ..config import (
    MARKET_OPEN_SEC, OPEN_END_SEC, CLOSE_START_SEC, MARKET_CLOSE_SEC,
    SIGNAL_TYPES, SIGNAL_IDX,
)
from ..data.standardize import StandardizedFeatures
from ..data.split import DataSplit
from ..schemes.base import WeightingScheme
from .approach_a import ApproachAResult, evaluate_approach_a
from .metrics import campbell_thompson_oos_r2


def classify_time_of_day(bucket_start_sec: float) -> str:
    if bucket_start_sec < OPEN_END_SEC:
        return "open"
    elif bucket_start_sec >= CLOSE_START_SEC:
        return "close"
    return "midday"


def compute_liquidity_quartiles(spread_avg: np.ndarray,
                                window_buckets: int = 30) -> np.ndarray:
    n = len(spread_avg)
    trailing_spread = np.full(n, np.nan)
    for i in range(n):
        start = max(0, i - window_buckets + 1)
        window = spread_avg[start:i + 1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            trailing_spread[i] = np.mean(valid)

    valid_mask = ~np.isnan(trailing_spread)
    quartiles = np.full(n, 0, dtype=int)
    if np.sum(valid_mask) >= 4:
        thresholds = np.percentile(trailing_spread[valid_mask], [25, 50, 75])
        for i in range(n):
            if not valid_mask[i]:
                quartiles[i] = 0
            elif trailing_spread[i] <= thresholds[0]:
                quartiles[i] = 1
            elif trailing_spread[i] <= thresholds[1]:
                quartiles[i] = 2
            elif trailing_spread[i] <= thresholds[2]:
                quartiles[i] = 3
            else:
                quartiles[i] = 4
    return quartiles


def compute_volatility_regime(contemp_returns: np.ndarray,
                              dates: list[str],
                              trailing_days: int = 20) -> np.ndarray:
    n = len(contemp_returns)
    dates_arr = np.array(dates)
    unique_dates = sorted(set(dates))
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}

    daily_vol = {}
    for d in unique_dates:
        mask = dates_arr == d
        rets = contemp_returns[mask]
        valid = rets[~np.isnan(rets)]
        daily_vol[d] = np.std(valid) if len(valid) > 1 else np.nan

    vol_series = np.array([daily_vol[d] for d in unique_dates])
    n_days = len(unique_dates)

    day_quartile = np.full(n_days, 0, dtype=int)
    for i in range(n_days):
        start = max(0, i - trailing_days)
        trailing = vol_series[start:i]
        valid = trailing[~np.isnan(trailing)]
        if len(valid) < 4 or np.isnan(vol_series[i]):
            continue
        thresholds = np.percentile(valid, [25, 50, 75])
        v = vol_series[i]
        if v <= thresholds[0]:
            day_quartile[i] = 1
        elif v <= thresholds[1]:
            day_quartile[i] = 2
        elif v <= thresholds[2]:
            day_quartile[i] = 3
        else:
            day_quartile[i] = 4

    result = np.zeros(n, dtype=int)
    for i in range(n):
        d_idx = date_to_idx.get(dates[i])
        if d_idx is not None:
            result[i] = day_quartile[d_idx]
    return result


def tag_strata(features: StandardizedFeatures) -> pd.DataFrame:
    bucket_size = features.bucket_size
    n = len(features.dates)

    if bucket_size == "1d":
        time_labels = ["midday"] * n
    else:
        from ..config import MARKET_OPEN_SEC, BUCKET_MINUTES
        bucket_min = BUCKET_MINUTES.get(bucket_size, 1)
        if bucket_min is None:
            bucket_min = 1
        time_labels = []
        for i in range(n):
            sec = MARKET_OPEN_SEC + features.bucket_indices[i] * bucket_min * 60
            time_labels.append(classify_time_of_day(sec))

    liq_q = compute_liquidity_quartiles(features.spread_avg)
    vol_q = compute_volatility_regime(features.contemp_returns, features.dates)

    return pd.DataFrame({
        "date": features.dates,
        "bucket_idx": features.bucket_indices,
        "time_of_day": time_labels,
        "liquidity_q": liq_q,
        "volatility_q": vol_q,
    })


def stratified_oos_r2(result: ApproachAResult,
                      strata_df: pd.DataFrame,
                      stratum_col: str) -> dict[str, float]:
    strata_values = strata_df[stratum_col].values
    n_result = len(result.actuals)
    n_strata = len(strata_values)

    if n_result != n_strata:
        strata_values = strata_values[-n_result:]

    groups = {}
    for label in np.unique(strata_values):
        if label == 0 or label == "":
            continue
        mask = strata_values == label
        if np.sum(mask) < 5:
            continue
        r2 = campbell_thompson_oos_r2(
            result.actuals[mask],
            result.predictions[mask],
            result.historical_means[mask],
        )
        groups[str(label)] = r2
    return groups


def run_stratified_horse_race(
    split: DataSplit,
    schemes: list[WeightingScheme],
    stratum_col: str,
    return_type: str = "contemp",
) -> pd.DataFrame:
    eval_features = split.val
    strata_df = tag_strata(eval_features)

    rows = []
    for scheme in schemes:
        try:
            result = evaluate_approach_a(split, scheme, return_type=return_type)
        except (ValueError, np.linalg.LinAlgError):
            continue

        stratum_r2 = stratified_oos_r2(result, strata_df, stratum_col)

        row = {
            "scheme": result.scheme_name,
            "return_type": return_type,
            "oos_r2_combined": result.oos_r2_combined,
        }
        for label, r2 in stratum_r2.items():
            row[f"oos_r2_{stratum_col}_{label}"] = r2
        rows.append(row)

    return pd.DataFrame(rows)
