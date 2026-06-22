from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import N_LEVELS, MARKET_OPEN_SEC, MARKET_CLOSE_SEC, BUCKET_MINUTES
from .decompose import DecomposedDay


@dataclass
class BucketedDay:
    date: str
    ticker: str
    bucket_size: str
    n_buckets: int
    bucket_start_sec: np.ndarray   # (n_buckets,)
    trade_ofi: np.ndarray          # (n_buckets, K)
    cancel_ofi: np.ndarray         # (n_buckets, K)
    submit_ofi: np.ndarray         # (n_buckets, K)
    avg_bid_sizes: np.ndarray      # (n_buckets, K)
    avg_ask_sizes: np.ndarray      # (n_buckets, K)
    open_price: np.ndarray         # (n_buckets,)
    close_price: np.ndarray        # (n_buckets,)
    spread_avg: np.ndarray         # (n_buckets,)


def bucket_day(decomposed: DecomposedDay, bucket_size_min: int,
               n_levels: int = N_LEVELS) -> BucketedDay:
    """
    Aggregate event-level decomposed OFI into fixed-frequency time buckets.
    OFI is summed within each bucket; book sizes and spread are averaged.
    """
    freq_sec = bucket_size_min * 60
    session_sec = MARKET_CLOSE_SEC - MARKET_OPEN_SEC
    n_buckets = session_sec // freq_sec

    bin_idx = ((decomposed.timestamps - MARKET_OPEN_SEC) / freq_sec).astype(int)
    bin_idx = np.clip(bin_idx, 0, n_buckets - 1)

    trade_ofi = np.zeros((n_buckets, n_levels))
    cancel_ofi = np.zeros((n_buckets, n_levels))
    submit_ofi = np.zeros((n_buckets, n_levels))
    bid_sums = np.zeros((n_buckets, n_levels))
    ask_sums = np.zeros((n_buckets, n_levels))
    spread_sums = np.zeros(n_buckets)
    counts = np.zeros(n_buckets)

    open_price = np.full(n_buckets, np.nan)
    close_price = np.full(n_buckets, np.nan)

    if len(bin_idx):
        np.add.at(trade_ofi, bin_idx, decomposed.trade_ofi)
        np.add.at(cancel_ofi, bin_idx, decomposed.cancel_ofi)
        np.add.at(submit_ofi, bin_idx, decomposed.submit_ofi)
        np.add.at(bid_sums, bin_idx, decomposed.bid_sizes)
        np.add.at(ask_sums, bin_idx, decomposed.ask_sizes)
        np.add.at(spread_sums, bin_idx, np.nan_to_num(decomposed.spread, nan=0.0))
        counts = np.bincount(bin_idx, minlength=n_buckets).astype(float)

    event_indices = np.arange(len(bin_idx))
    first_idx = np.full(n_buckets, len(bin_idx), dtype=int)
    last_idx = np.full(n_buckets, -1, dtype=int)
    if len(bin_idx):
        np.minimum.at(first_idx, bin_idx, event_indices)
        np.maximum.at(last_idx, bin_idx, event_indices)

    # Compute averages for bins with events
    nonzero = counts > 0
    bid_avg = np.zeros_like(bid_sums)
    ask_avg = np.zeros_like(ask_sums)
    spread_avg = np.zeros(n_buckets)

    bid_avg[nonzero] = bid_sums[nonzero] / counts[nonzero, np.newaxis]
    ask_avg[nonzero] = ask_sums[nonzero] / counts[nonzero, np.newaxis]
    spread_avg[nonzero] = spread_sums[nonzero] / counts[nonzero]

    if np.any(nonzero):
        open_price[nonzero] = decomposed.mid_price[first_idx[nonzero]]
        close_price[nonzero] = decomposed.mid_price[last_idx[nonzero]]

    bucket_size_str = f"{bucket_size_min}min"
    bucket_start_sec = np.arange(n_buckets) * freq_sec + MARKET_OPEN_SEC

    return BucketedDay(
        date=decomposed.date, ticker=decomposed.ticker,
        bucket_size=bucket_size_str, n_buckets=n_buckets,
        bucket_start_sec=bucket_start_sec,
        trade_ofi=trade_ofi, cancel_ofi=cancel_ofi, submit_ofi=submit_ofi,
        avg_bid_sizes=bid_avg, avg_ask_sizes=ask_avg,
        open_price=open_price, close_price=close_price,
        spread_avg=spread_avg,
    )


def bucket_day_daily(decomposed: DecomposedDay,
                     n_levels: int = N_LEVELS) -> BucketedDay:
    """Full-day single bucket (n_buckets=1)."""
    n = len(decomposed.timestamps)
    if n == 0:
        z = np.zeros((1, n_levels))
        return BucketedDay(
            date=decomposed.date, ticker=decomposed.ticker,
            bucket_size="1d", n_buckets=1,
            bucket_start_sec=np.array([MARKET_OPEN_SEC]),
            trade_ofi=z, cancel_ofi=z.copy(), submit_ofi=z.copy(),
            avg_bid_sizes=z.copy(), avg_ask_sizes=z.copy(),
            open_price=np.array([np.nan]), close_price=np.array([np.nan]),
            spread_avg=np.array([0.0]),
        )

    trade_ofi = decomposed.trade_ofi.sum(axis=0, keepdims=True)
    cancel_ofi = decomposed.cancel_ofi.sum(axis=0, keepdims=True)
    submit_ofi = decomposed.submit_ofi.sum(axis=0, keepdims=True)
    avg_bid = decomposed.bid_sizes.mean(axis=0, keepdims=True)
    avg_ask = decomposed.ask_sizes.mean(axis=0, keepdims=True)

    valid_spread = decomposed.spread[~np.isnan(decomposed.spread)]
    spread_avg = np.array([valid_spread.mean() if len(valid_spread) > 0 else 0.0])

    open_price = np.array([decomposed.mid_price[0]])
    close_price = np.array([decomposed.mid_price[-1]])

    return BucketedDay(
        date=decomposed.date, ticker=decomposed.ticker,
        bucket_size="1d", n_buckets=1,
        bucket_start_sec=np.array([MARKET_OPEN_SEC]),
        trade_ofi=trade_ofi, cancel_ofi=cancel_ofi, submit_ofi=submit_ofi,
        avg_bid_sizes=avg_bid, avg_ask_sizes=avg_ask,
        open_price=open_price, close_price=close_price,
        spread_avg=spread_avg,
    )


def bucket_all_days(days: list[DecomposedDay],
                    bucket_size: str,
                    n_levels: int = N_LEVELS) -> list[BucketedDay]:
    """Process all days at a given bucket size."""
    minutes = BUCKET_MINUTES[bucket_size]
    if minutes is None:
        return [bucket_day_daily(d, n_levels) for d in days]
    return [bucket_day(d, minutes, n_levels) for d in days]
