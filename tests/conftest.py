from __future__ import annotations

import numpy as np
import pandas as pd

from src.v4.core import DailyPanel


def daily_days(n=20):
    days = []
    for index in range(n):
        base = float(index + 1)
        values = np.full((2, 10), base)
        days.append({
            "date": f"2016-01-{index + 1:02d}",
            "bucket_start_sec": np.array([34200, 34500]),
            "open_price": np.array([100.0 + index, 100.25 + index]),
            "close_price": np.array([100.25 + index, 100.5 + index]),
            "spread_avg": np.array([0.02, 0.02]),
            "trade": values.copy(), "cancel": values.copy() * 2,
            "submit": values.copy() * 3,
            "open": 100.0 + index, "close": 100.5 + index, "spread": 0.02,
        })
    return days


def intraday_days(start="2022-01-03", n=12, buckets=8):
    days = []
    for index, date in enumerate(pd.date_range(start, periods=n, freq="D")):
        base = float(index + 1)
        values = np.full((buckets, 10), base)
        prices = 100.0 + index + 0.1 * np.arange(buckets + 1)
        days.append({
            "date": date.strftime("%Y-%m-%d"),
            "bucket_start_sec": 34200 + 60 * np.arange(buckets),
            "open_price": prices[:buckets], "close_price": prices[1:buckets + 1],
            "spread_avg": np.full(buckets, 0.02),
            "trade": values.copy(), "cancel": values.copy() * 2,
            "submit": values.copy() * 3,
            "open": float(prices[0]), "close": float(prices[buckets]), "spread": 0.02,
        })
    return days


def one_trade_daily_panel():
    frame = pd.DataFrame({
        "ticker": ["AAA"], "date": ["2020-01-02"], "target_date": ["2020-01-03"],
        "split": ["test"],
        "clcl": [0.005], "entry_clcl": [100.0], "exit_clcl": [100.5],
        "entry_spread": [0.0], "exit_spread": [0.0],
        "entry_spread_clcl": [0.0], "exit_spread_clcl": [0.0],
    })
    levels = {s: np.zeros((1, 10)) for s in ("trade", "cancel", "submit")}
    return DailyPanel(frame, levels, "1d")
