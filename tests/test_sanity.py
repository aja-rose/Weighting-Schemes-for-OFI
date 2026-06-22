from __future__ import annotations

import numpy as np

from src.data.loader import RawDay
from src.data.sanity import sanity_check_raw_day


def test_sanity_flags_crossed_or_locked_books():
    raw = RawDay(
        date="2022-01-03",
        ticker="TEST",
        timestamps=np.array([34200.0, 34200.1]),
        event_types=np.array([1, 1], dtype=np.int32),
        order_ids=np.array([1, 2], dtype=np.int64),
        sizes=np.array([100, 100], dtype=np.int32),
        prices=np.array([1_000_100, 1_000_000], dtype=np.int64),
        directions=np.array([1, -1], dtype=np.int32),
        ask_prices=np.array([[1_000_000] + [9_999_999_999] * 9] * 2, dtype=np.int64),
        ask_sizes=np.array([[100] + [0] * 9] * 2, dtype=np.int32),
        bid_prices=np.array([[1_000_100] + [0] * 9] * 2, dtype=np.int64),
        bid_sizes=np.array([[100] + [0] * 9] * 2, dtype=np.int32),
    )

    row = sanity_check_raw_day(raw)

    assert row["crossed_or_locked_book_fraction"] == 1.0
    assert "crossed_or_locked_book_fraction" in row["warning_flags"]
