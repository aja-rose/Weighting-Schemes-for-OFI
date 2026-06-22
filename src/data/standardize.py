from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import N_LEVELS, ZSCORE_WINDOW_DEFAULT
from .bucket import BucketedDay


@dataclass
class StandardizedFeatures:
    dates: list[str]
    bucket_indices: np.ndarray     # (T,) bucket index within its day
    z_ofi: np.ndarray              # (T, 3, K) — [trade, cancel, submit]
    raw_ofi: np.ndarray            # (T, 3, K)
    contemp_returns: np.ndarray    # (T,)
    forward_returns: np.ndarray    # (T,)
    clcl: np.ndarray | None
    clop: np.ndarray | None
    tm_opcl: np.ndarray | None
    avg_bid_sizes: np.ndarray      # (T, K)
    avg_ask_sizes: np.ndarray      # (T, K)
    spread_avg: np.ndarray         # (T,)
    mid_price: np.ndarray          # (T,) average mid-price per bucket, in dollars
    bucket_size: str
    zscore_window: int


def rolling_zscore(
    bucketed_days: list[BucketedDay],
    contemp_ret: np.ndarray,
    fwd_ret: np.ndarray,
    window_days: int = ZSCORE_WINDOW_DEFAULT,
    min_periods: int = 3,
    markout: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    n_levels: int = N_LEVELS,
    raw: bool = False,
    train_end_date: str | None = None,
) -> StandardizedFeatures:
    """
    Rolling z-score standardisation per signal type, per level,
    using a trailing window of trading days.

    z_{t,j,k} = (OFI_{t,j,k} - mu) / sigma

    where mu, sigma are computed over all buckets in the trailing
    window_days trading days. Strictly trailing (no look-ahead).
    Near-zero sigma -> z-score set to 0.

    If raw=True, skip z-scoring entirely (z_ofi = raw_ofi).
    """
    # Build per-day metadata: how many buckets each day has
    day_n_buckets = [d.n_buckets for d in bucketed_days]
    n_days = len(bucketed_days)
    total_T = sum(day_n_buckets)

    # Stack all OFI into (T, 3, K)
    raw_ofi = np.zeros((total_T, 3, n_levels))
    dates: list[str] = []
    bucket_indices = np.zeros(total_T, dtype=int)
    avg_bid = np.zeros((total_T, n_levels))
    avg_ask = np.zeros((total_T, n_levels))
    spread_avg = np.zeros(total_T)
    mid_price = np.full(total_T, np.nan)

    offset = 0
    for d_idx, day in enumerate(bucketed_days):
        n = day.n_buckets
        raw_ofi[offset:offset + n, 0, :] = day.trade_ofi
        raw_ofi[offset:offset + n, 1, :] = day.cancel_ofi
        raw_ofi[offset:offset + n, 2, :] = day.submit_ofi
        avg_bid[offset:offset + n] = day.avg_bid_sizes
        avg_ask[offset:offset + n] = day.avg_ask_sizes
        spread_avg[offset:offset + n] = day.spread_avg
        mid_price[offset:offset + n] = (day.open_price + day.close_price) / 2.0
        bucket_indices[offset:offset + n] = np.arange(n)
        dates.extend([day.date] * n)
        offset += n

    if raw:
        clcl = markout[0] if markout else None
        clop = markout[1] if markout else None
        tm_opcl = markout[2] if markout else None
        return StandardizedFeatures(
            dates=dates,
            bucket_indices=bucket_indices,
            z_ofi=raw_ofi.copy(),
            raw_ofi=raw_ofi,
            contemp_returns=contemp_ret,
            forward_returns=fwd_ret,
            clcl=clcl, clop=clop, tm_opcl=tm_opcl,
            avg_bid_sizes=avg_bid,
            avg_ask_sizes=avg_ask,
            spread_avg=spread_avg,
            mid_price=mid_price,
            bucket_size=bucketed_days[0].bucket_size if bucketed_days else "",
            zscore_window=0,
        )

    # Compute day boundaries (cumulative bucket counts)
    day_ends = np.cumsum(day_n_buckets)  # day_ends[i] = first index AFTER day i
    day_starts = np.concatenate([[0], day_ends[:-1]])

    # If train_end_date is set, find the cutoff day index so that
    # val/test observations use only training-period reference data.
    train_cutoff_day = None
    if train_end_date is not None:
        for i, day in enumerate(bucketed_days):
            if day.date > train_end_date:
                train_cutoff_day = i
                break

    # Rolling z-score: for each day d, use data from days [d-window_days, d) as reference
    z_ofi = np.full_like(raw_ofi, np.nan)
    SIGMA_FLOOR = 1e-10

    for d in range(n_days):
        if train_cutoff_day is not None and d >= train_cutoff_day:
            ref_end_day = train_cutoff_day
            ref_start_day = max(0, ref_end_day - window_days)
        else:
            ref_end_day = d  # exclusive — strictly trailing
            ref_start_day = max(0, d - window_days)

        if ref_end_day - ref_start_day < min_periods:
            continue

        # Gather all reference buckets
        ref_begin = day_starts[ref_start_day]
        ref_end = day_ends[ref_end_day - 1]
        ref_data = raw_ofi[ref_begin:ref_end]  # (n_ref, 3, K)

        mu = ref_data.mean(axis=0)   # (3, K)
        sigma = ref_data.std(axis=0)  # (3, K)
        sigma = np.where(sigma < SIGMA_FLOOR, 1.0, sigma)

        cur_begin = day_starts[d]
        cur_end = day_ends[d]
        z_ofi[cur_begin:cur_end] = (raw_ofi[cur_begin:cur_end] - mu) / sigma

    # Replace any remaining NaN from near-zero sigma with 0
    z_ofi = np.nan_to_num(z_ofi, nan=0.0)

    clcl = markout[0] if markout else None
    clop = markout[1] if markout else None
    tm_opcl = markout[2] if markout else None

    return StandardizedFeatures(
        dates=dates,
        bucket_indices=bucket_indices,
        z_ofi=z_ofi,
        raw_ofi=raw_ofi,
        contemp_returns=contemp_ret,
        forward_returns=fwd_ret,
        clcl=clcl, clop=clop, tm_opcl=tm_opcl,
        avg_bid_sizes=avg_bid,
        avg_ask_sizes=avg_ask,
        spread_avg=spread_avg,
        mid_price=mid_price,
        bucket_size=bucketed_days[0].bucket_size if bucketed_days else "",
        zscore_window=window_days,
    )
