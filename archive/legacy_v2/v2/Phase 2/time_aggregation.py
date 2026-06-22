"""
Phase 2: Calendar-time aggregation for LOBSTER event data.

Converts event-level LOB snapshots to fixed-frequency (1-minute default)
calendar-time bins, computing aggregated OFI, queue sizes, and forward
returns for the expanding-window evaluation.

The Phase 0 data loader produces event-level data where each row is a LOB
event. Returns in that file (return_h) are h-event shifts, NOT h-minute
shifts. This module fixes that by binning to calendar time and computing
proper h-minute forward returns.
"""

import pandas as pd
from pathlib import Path
import re
import importlib.util

MARKET_OPEN_SEC = 34200
MARKET_CLOSE_SEC = 57600


def aggregate_day_to_minutes(
    df: pd.DataFrame,
    n_levels: int = 10,
    freq_minutes: int = 1,
) -> pd.DataFrame:
    """
    Aggregate event-level LOBSTER data to calendar-time bins
    within regular trading hours (9:30 AM – 4:00 PM).

    OFI and queue sizes are averaged over events in each bin.
    Mid-price is the last valid observation in each bin.
    Forward returns are computed from consecutive bin-end mid-prices.

    Parameters
    ----------
    df : pd.DataFrame
        Output from Phase 0 data_loader.load_lobster_day().
    n_levels : int
    freq_minutes : int

    Returns
    -------
    pd.DataFrame
        One row per minute bin (390 bins for 1-minute frequency).
        Bins with no events have NaN values.
    """
    mask = (df['timestamp'] >= MARKET_OPEN_SEC) & (df['timestamp'] < MARKET_CLOSE_SEC)
    rth = df.loc[mask].copy()
    if len(rth) == 0:
        return pd.DataFrame()

    freq_sec = freq_minutes * 60
    n_bins = (MARKET_CLOSE_SEC - MARKET_OPEN_SEC) // freq_sec
    rth['bin'] = ((rth['timestamp'] - MARKET_OPEN_SEC) / freq_sec).astype(int)
    rth = rth[rth['bin'] < n_bins]

    agg = {'mid_price': 'last', 'spread': 'mean', 'timestamp': 'last'}
    for k in range(1, n_levels + 1):
        agg[f'OFI_{k}'] = 'mean'
        agg[f'bid_size_{k}'] = 'mean'
        agg[f'ask_size_{k}'] = 'mean'

    binned = rth.groupby('bin').agg(agg)

    # Reindex to full set of minute bins so shift() aligns to actual minutes
    binned = binned.reindex(range(n_bins))

    binned['bin_start_sec'] = binned.index * freq_sec + MARKET_OPEN_SEC

    for h in [1, 5, 10]:
        future = binned['mid_price'].shift(-h)
        binned[f'return_{h}'] = (
            (future - binned['mid_price']) / binned['mid_price'] * 100
        )

    return binned.reset_index(drop=True)


def discover_trading_days(data_dir: str) -> list:
    """
    Scan a LOBSTER directory for (date, msg_path, book_path) triples,
    sorted by date.
    """
    data_path = Path(data_dir)
    pattern = re.compile(
        r'^([A-Z]+)_(\d{4}-\d{2}-\d{2})_(\d+)_(\d+)_message_(\d+)\.csv$'
    )
    days = {}
    for f in sorted(data_path.iterdir()):
        m = pattern.match(f.name)
        if m:
            ticker, date_str = m.group(1), m.group(2)
            ts_start, ts_end, levels = m.group(3), m.group(4), m.group(5)
            book_name = (
                f"{ticker}_{date_str}_{ts_start}_{ts_end}_orderbook_{levels}.csv"
            )
            book_path = data_path / book_name
            if book_path.exists():
                days[date_str] = (date_str, str(f), str(book_path))
    return [days[d] for d in sorted(days)]


def load_all_days(
    data_dir: str,
    n_levels: int = 10,
    cache_path: str = None,
    verbose: bool = True,
) -> dict:
    """
    Load and aggregate all trading days in a LOBSTER directory.
    Optionally cache the result as a pickle for fast reload.

    Returns {date_str: binned_DataFrame}.
    """
    if cache_path and Path(cache_path).exists():
        import pickle
        if verbose:
            print(f"Loading cached data from {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    loader_path = (
        Path(__file__).resolve().parent.parent / "Phase 0" / "data_loader.py"
    )
    spec = importlib.util.spec_from_file_location("data_loader", str(loader_path))
    data_loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data_loader)

    trading_days = discover_trading_days(data_dir)
    if verbose:
        print(f"Found {len(trading_days)} trading days in {Path(data_dir).name}")

    daily_data = {}
    for i, (date_str, msg_path, book_path) in enumerate(trading_days):
        if verbose and (i + 1) % 25 == 0:
            print(f"  Loading day {i + 1}/{len(trading_days)}: {date_str}")
        raw = data_loader.load_lobster_day(msg_path, book_path, n_levels)
        binned = aggregate_day_to_minutes(raw, n_levels)
        if len(binned) > 0:
            daily_data[date_str] = binned

    if verbose:
        total_bins = sum(len(df) for df in daily_data.values())
        print(f"Loaded {len(daily_data)} days, {total_bins} total 1-min bins")

    if cache_path:
        import pickle
        if verbose:
            print(f"Caching to {cache_path}")
        with open(cache_path, 'wb') as f:
            pickle.dump(daily_data, f)

    return daily_data
