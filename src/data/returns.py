from __future__ import annotations

import numpy as np

from .bucket import BucketedDay


def compute_intraday_returns(
    bucketed_days: list[BucketedDay],
) -> tuple[np.ndarray, np.ndarray]:
    """
    For intraday buckets: compute contemporaneous and one-step-forward returns.

    Contemporaneous: (close - open) / open within each bucket.
    Forward: next bucket's close vs this bucket's close.
    Cross-day boundaries produce NaN.

    Returns (contemp, forward) each shape (total_buckets,).
    """
    all_contemp = []
    all_forward = []

    for day in bucketed_days:
        contemp = (day.close_price - day.open_price) / day.open_price
        all_contemp.append(contemp)

        forward = np.full(day.n_buckets, np.nan)
        if day.n_buckets > 1:
            forward[:-1] = (
                (day.close_price[1:] - day.close_price[:-1]) / day.close_price[:-1]
            )
        all_forward.append(forward)

    return np.concatenate(all_contemp), np.concatenate(all_forward)


def compute_markout_returns(
    daily_buckets: list[BucketedDay],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For daily buckets only. Compute next-day markout returns.

    CLCL[t] = (close_{t+1} - close_t) / close_t
    CLOP[t] = (open_{t+1} - close_t) / close_t
    tm_OPCL[t] = (close_{t+1} - open_{t+1}) / open_{t+1}

    Last day gets NaN. Returns (clcl, clop, tm_opcl) each shape (n_days,).
    """
    n = len(daily_buckets)
    clcl = np.full(n, np.nan)
    clop = np.full(n, np.nan)
    tm_opcl = np.full(n, np.nan)

    for t in range(n - 1):
        c_t = daily_buckets[t].close_price[0]
        c_next = daily_buckets[t + 1].close_price[0]
        o_next = daily_buckets[t + 1].open_price[0]

        clcl[t] = (c_next - c_t) / c_t
        clop[t] = (o_next - c_t) / c_t
        tm_opcl[t] = (c_next - o_next) / o_next

    return clcl, clop, tm_opcl
