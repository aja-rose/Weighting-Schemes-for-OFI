from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import (
    N_LEVELS, MARKET_OPEN_SEC, MARKET_CLOSE_SEC,
    TRADE_EVENTS, CANCEL_EVENTS, SUBMIT_EVENTS,
)
from .loader import RawDay


@dataclass
class DecomposedDay:
    date: str
    ticker: str
    timestamps: np.ndarray     # (n_rth,)
    trade_ofi: np.ndarray      # (n_rth, K)
    cancel_ofi: np.ndarray     # (n_rth, K)
    submit_ofi: np.ndarray     # (n_rth, K)
    bid_sizes: np.ndarray      # (n_rth, K)
    ask_sizes: np.ndarray      # (n_rth, K)
    mid_price: np.ndarray      # (n_rth,)
    spread: np.ndarray         # (n_rth,)


def _map_price_to_level(price: int, book_prices: np.ndarray,
                        n_levels: int) -> int:
    """
    Find which level (0-indexed) a price corresponds to.
    Returns -1 if not found within top K levels.
    """
    for k in range(n_levels):
        if book_prices[k] == price:
            return k
    return -1


def _compute_ofi_arrays(raw: RawDay, rth_mask: np.ndarray,
                        n_levels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each RTH event, populate trade_ofi, cancel_ofi, submit_ofi arrays.

    Sign convention: positive = buy pressure.
      Submit:  bid-side submit → +size at level k;  ask-side submit → -size at level k
      Cancel:  bid-side cancel → -size at level k;  ask-side cancel → +size at level k
      Trade:   sell aggressor (dir=1, hits bid) → -size;  buy aggressor (dir=-1, hits ask) → +size

    Level mapping:
      Submissions → match price in POST-event book (the submission itself appears)
      Cancels/Trades → match price in PRE-event book (the order was there before)
    """
    rth_indices = np.where(rth_mask)[0]
    n = len(rth_indices)

    trade_ofi = np.zeros((n, n_levels), dtype=np.float64)
    cancel_ofi = np.zeros((n, n_levels), dtype=np.float64)
    submit_ofi = np.zeros((n, n_levels), dtype=np.float64)

    for i, idx in enumerate(rth_indices):
        ev = raw.event_types[idx]
        direction = raw.directions[idx]
        size = raw.sizes[idx]
        price = raw.prices[idx]

        if ev in SUBMIT_EVENTS:
            # Post-event book contains the new submission
            if direction == 1:  # bid-side
                k = _map_price_to_level(price, raw.bid_prices[idx], n_levels)
                if k >= 0:
                    submit_ofi[i, k] = size
            else:  # ask-side
                k = _map_price_to_level(price, raw.ask_prices[idx], n_levels)
                if k >= 0:
                    submit_ofi[i, k] = -size

        elif ev in CANCEL_EVENTS:
            # Pre-event book had the order; use idx-1 if available
            pre = idx - 1 if idx > 0 else idx
            if direction == 1:  # bid-side cancel → removes buy pressure
                k = _map_price_to_level(price, raw.bid_prices[pre], n_levels)
                if k >= 0:
                    cancel_ofi[i, k] = -size
            else:  # ask-side cancel → removes sell pressure → positive
                k = _map_price_to_level(price, raw.ask_prices[pre], n_levels)
                if k >= 0:
                    cancel_ofi[i, k] = size

        elif ev in TRADE_EVENTS:
            pre = idx - 1 if idx > 0 else idx
            if direction == 1:  # sell aggressor hits bid
                k = _map_price_to_level(price, raw.bid_prices[pre], n_levels)
                if k >= 0:
                    trade_ofi[i, k] = -size
            else:  # buy aggressor hits ask
                k = _map_price_to_level(price, raw.ask_prices[pre], n_levels)
                if k >= 0:
                    trade_ofi[i, k] = size

    return trade_ofi, cancel_ofi, submit_ofi


def decompose_day(raw: RawDay, n_levels: int = N_LEVELS) -> DecomposedDay:
    """
    Filter to regular trading hours, decompose each event into
    trade/cancel/submit OFI at each level.
    """
    rth_mask = (raw.timestamps >= MARKET_OPEN_SEC) & (raw.timestamps < MARKET_CLOSE_SEC)
    rth_indices = np.where(rth_mask)[0]

    if len(rth_indices) == 0:
        empty = np.empty((0, n_levels), dtype=np.float64)
        return DecomposedDay(
            date=raw.date, ticker=raw.ticker,
            timestamps=np.empty(0),
            trade_ofi=empty, cancel_ofi=empty, submit_ofi=empty,
            bid_sizes=empty, ask_sizes=empty,
            mid_price=np.empty(0), spread=np.empty(0),
        )

    trade_ofi, cancel_ofi, submit_ofi = _compute_ofi_arrays(raw, rth_mask, n_levels)

    timestamps = raw.timestamps[rth_indices]
    bid_sizes = raw.bid_sizes[rth_indices].astype(np.float64)
    ask_sizes = raw.ask_sizes[rth_indices].astype(np.float64)

    best_bid = raw.bid_prices[rth_indices, 0].astype(np.float64)
    best_ask = raw.ask_prices[rth_indices, 0].astype(np.float64)

    valid = (best_bid > 0) & (best_ask > 0) & (best_ask < 9_999_999_999)
    mid_price = np.where(valid, (best_bid + best_ask) / 2.0 / 10_000, np.nan)
    spread = np.where(valid, (best_ask - best_bid) / 10_000, np.nan)

    return DecomposedDay(
        date=raw.date, ticker=raw.ticker,
        timestamps=timestamps,
        trade_ofi=trade_ofi, cancel_ofi=cancel_ofi, submit_ofi=submit_ofi,
        bid_sizes=bid_sizes, ask_sizes=ask_sizes,
        mid_price=mid_price, spread=spread,
    )
