from copy import deepcopy

import numpy as np
import pandas as pd

from ..config import SIGNAL_IDX
from ..data.standardize import StandardizedFeatures
from ..schemes.base import WeightingScheme


def compute_weight_stability(
    features: StandardizedFeatures,
    scheme: WeightingScheme,
    signal_type: str = "trade",
    step_days: int = 21,
    min_train_days: int = 63,
) -> pd.DataFrame:
    """
    Fit scheme on expanding training windows and track weight vector changes.

    Returns DataFrame with columns:
        window_end_date, weights, cosine_sim, l2_dist, max_change
    """
    j = SIGNAL_IDX[signal_type]
    unique_dates = sorted(set(features.dates))
    n_days = len(unique_dates)

    if n_days < min_train_days + step_days:
        return pd.DataFrame()

    dates_arr = np.array(features.dates)
    weight_snapshots = []

    for end_day_idx in range(min_train_days, n_days, step_days):
        end_date = unique_dates[end_day_idx]
        mask = dates_arr <= end_date
        valid_ret = ~np.isnan(features.contemp_returns[mask])
        z_ofi_j = features.z_ofi[mask, j, :][valid_ret]
        returns = features.contemp_returns[mask][valid_ret]
        bid = features.avg_bid_sizes[mask][valid_ret]
        ask = features.avg_ask_sizes[mask][valid_ret]

        if len(returns) < 10:
            continue

        s = deepcopy(scheme)
        try:
            s.fit(z_ofi_j, returns=returns, bid_sizes=bid, ask_sizes=ask)
            w = s.get_weights()
        except Exception:
            continue

        weight_snapshots.append({"date": end_date, "weights": w.copy()})

    if len(weight_snapshots) < 2:
        return pd.DataFrame()

    rows = []
    for i, snap in enumerate(weight_snapshots):
        row = {"window_end_date": snap["date"], "weights": snap["weights"]}
        if i > 0:
            w_prev = weight_snapshots[i - 1]["weights"]
            w_curr = snap["weights"]
            norm_prev = np.linalg.norm(w_prev)
            norm_curr = np.linalg.norm(w_curr)
            if norm_prev > 0 and norm_curr > 0:
                row["cosine_sim"] = float(
                    np.dot(w_prev, w_curr) / (norm_prev * norm_curr))
            else:
                row["cosine_sim"] = 1.0
            row["l2_dist"] = float(np.linalg.norm(w_curr - w_prev))
            row["max_change"] = float(np.max(np.abs(w_curr - w_prev)))
        else:
            row["cosine_sim"] = np.nan
            row["l2_dist"] = np.nan
            row["max_change"] = np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_stability(stability_df: pd.DataFrame) -> dict:
    """Summarize weight stability metrics."""
    if stability_df.empty:
        return {
            "mean_cosine_sim": np.nan,
            "std_cosine_sim": np.nan,
            "mean_l2": np.nan,
            "n_windows": 0,
        }
    cos = stability_df["cosine_sim"].dropna()
    l2 = stability_df["l2_dist"].dropna()
    return {
        "mean_cosine_sim": float(cos.mean()) if len(cos) > 0 else np.nan,
        "std_cosine_sim": float(cos.std()) if len(cos) > 0 else np.nan,
        "mean_l2": float(l2.mean()) if len(l2) > 0 else np.nan,
        "n_windows": len(stability_df),
    }
