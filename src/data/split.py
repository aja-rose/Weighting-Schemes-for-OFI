from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import SPLIT_TRAIN_END, SPLIT_VAL_END, SPLIT_RATIOS
from .standardize import StandardizedFeatures


@dataclass
class DataSplit:
    train: StandardizedFeatures
    val: StandardizedFeatures
    test: StandardizedFeatures
    train_dates: list[str]
    val_dates: list[str]
    test_dates: list[str]


def _slice_features(features: StandardizedFeatures,
                    mask: np.ndarray) -> StandardizedFeatures:
    """Extract a subset of rows from StandardizedFeatures."""
    dates = [d for d, m in zip(features.dates, mask) if m]
    return StandardizedFeatures(
        dates=dates,
        bucket_indices=features.bucket_indices[mask],
        z_ofi=features.z_ofi[mask],
        raw_ofi=features.raw_ofi[mask],
        contemp_returns=features.contemp_returns[mask],
        forward_returns=features.forward_returns[mask],
        clcl=features.clcl[mask] if features.clcl is not None else None,
        clop=features.clop[mask] if features.clop is not None else None,
        tm_opcl=features.tm_opcl[mask] if features.tm_opcl is not None else None,
        avg_bid_sizes=features.avg_bid_sizes[mask],
        avg_ask_sizes=features.avg_ask_sizes[mask],
        spread_avg=features.spread_avg[mask],
        mid_price=features.mid_price[mask],
        bucket_size=features.bucket_size,
        zscore_window=features.zscore_window,
    )


def temporal_split(
    features: StandardizedFeatures,
    split_dates: tuple[str, str] | None = None,
    split_ratios: tuple[float, float, float] = SPLIT_RATIOS,
) -> DataSplit:
    """
    Split by date. If split_dates=(train_end, val_end) given, use those
    cutoffs. Otherwise apply ratios to unique dates.
    """
    dates_arr = np.array(features.dates)
    unique_dates = sorted(set(features.dates))

    if split_dates is not None:
        train_end, val_end = split_dates
    else:
        n = len(unique_dates)
        i_train = int(n * split_ratios[0])
        i_val = int(n * (split_ratios[0] + split_ratios[1]))
        train_end = unique_dates[i_train - 1]
        val_end = unique_dates[i_val - 1]

    train_mask = dates_arr <= train_end
    val_mask = (dates_arr > train_end) & (dates_arr <= val_end)
    test_mask = dates_arr > val_end

    train_dates = sorted(set(d for d, m in zip(features.dates, train_mask) if m))
    val_dates = sorted(set(d for d, m in zip(features.dates, val_mask) if m))
    test_dates = sorted(set(d for d, m in zip(features.dates, test_mask) if m))

    return DataSplit(
        train=_slice_features(features, train_mask),
        val=_slice_features(features, val_mask),
        test=_slice_features(features, test_mask),
        train_dates=train_dates,
        val_dates=val_dates,
        test_dates=test_dates,
    )
