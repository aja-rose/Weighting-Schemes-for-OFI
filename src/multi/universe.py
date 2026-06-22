from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.loader import (
    discover_trading_days, load_lobster_day,
    discover_trading_days_7z, load_lobster_or_reconstructed_day_7z,
)

DEFAULT_TICKERS: list[str] = []


@dataclass
class StockMeta:
    ticker: str
    gics_sector: str
    avg_daily_volume: float
    avg_spread: float
    liquidity_quartile: int
    data_dir: str


def _compute_stock_stats(data_dir: str, ticker: str = None) -> tuple[float, float]:
    """Compute avg daily volume (shares) and avg spread (dollars) from data."""
    from .runner import _is_7z_layout

    use_7z = _is_7z_layout(data_dir)

    if use_7z:
        days_7z = discover_trading_days_7z(data_dir, ticker=ticker)
        if not days_7z:
            return 0.0, 0.0
    else:
        days = discover_trading_days(data_dir, ticker=ticker)
        if not days:
            return 0.0, 0.0

    daily_volumes = []
    daily_spreads = []

    def _accumulate(raw):
        daily_volumes.append(float(np.sum(np.abs(raw.sizes))))
        best_ask = raw.ask_prices[:, 0].astype(float) / 10000.0
        best_bid = raw.bid_prices[:, 0].astype(float) / 10000.0
        spreads = best_ask - best_bid
        valid = spreads > 0
        if np.any(valid):
            daily_spreads.append(float(np.mean(spreads[valid])))

    if use_7z:
        for date_str, archive_path in days_7z:
            try:
                _accumulate(load_lobster_or_reconstructed_day_7z(
                    archive_path, ticker, date_str
                ))
            except Exception:
                continue
    else:
        for _, msg_path, book_path in days:
            try:
                _accumulate(load_lobster_day(msg_path, book_path))
            except Exception:
                continue

    avg_vol = float(np.mean(daily_volumes)) if daily_volumes else 0.0
    avg_spread = float(np.mean(daily_spreads)) if daily_spreads else 0.0
    return avg_vol, avg_spread


def _assign_liquidity_quartiles(stocks: list[StockMeta]) -> None:
    """Assign liquidity quartiles based on avg_spread (wider spread = less liquid)."""
    if len(stocks) < 4:
        for s in stocks:
            s.liquidity_quartile = 1
        return

    spreads = np.array([s.avg_spread for s in stocks])
    thresholds = np.percentile(spreads, [25, 50, 75])

    for s in stocks:
        if s.avg_spread <= thresholds[0]:
            s.liquidity_quartile = 1
        elif s.avg_spread <= thresholds[1]:
            s.liquidity_quartile = 2
        elif s.avg_spread <= thresholds[2]:
            s.liquidity_quartile = 3
        else:
            s.liquidity_quartile = 4


def load_universe(csv_path: str) -> list[StockMeta]:
    """
    Load stock universe from a CSV with columns: ticker, gics_sector, data_dir.
    Computes avg_spread and liquidity_quartile from the data.
    """
    df = pd.read_csv(csv_path)
    required = {"ticker", "gics_sector", "data_dir"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must have columns: {required}, got {set(df.columns)}")

    stocks = []
    for _, row in df.iterrows():
        avg_vol, avg_spread = _compute_stock_stats(row["data_dir"], ticker=row["ticker"])
        stocks.append(StockMeta(
            ticker=row["ticker"],
            gics_sector=row["gics_sector"],
            avg_daily_volume=avg_vol,
            avg_spread=avg_spread,
            liquidity_quartile=0,
            data_dir=row["data_dir"],
        ))

    _assign_liquidity_quartiles(stocks)
    return stocks


def build_sector_map(universe: list[StockMeta]) -> dict[str, str]:
    """Returns {ticker: gics_sector} for cross-impact analysis."""
    return {s.ticker: s.gics_sector for s in universe}


def build_liquidity_groups(universe: list[StockMeta]) -> dict[str, int]:
    """Returns {ticker: liquidity_quartile} for estimation_specs."""
    return {s.ticker: s.liquidity_quartile for s in universe}
