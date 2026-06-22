from __future__ import annotations

import numpy as np

from src.config import MARKET_OPEN_SEC
from src.data.bucket import bucket_day
from src.data.decompose import DecomposedDay


def test_bucket_day_vectorized_aggregation_matches_expected_values():
    timestamps = np.array([
        MARKET_OPEN_SEC + 1,
        MARKET_OPEN_SEC + 60,
        MARKET_OPEN_SEC + 5 * 60 + 1,
    ], dtype=float)
    base = np.arange(30, dtype=float).reshape(3, 10)
    decomposed = DecomposedDay(
        date="2022-01-03",
        ticker="TEST",
        timestamps=timestamps,
        trade_ofi=base,
        cancel_ofi=base + 100,
        submit_ofi=base + 200,
        bid_sizes=base + 300,
        ask_sizes=base + 400,
        mid_price=np.array([10.0, 10.5, 11.0]),
        spread=np.array([0.1, np.nan, 0.3]),
    )

    bucketed = bucket_day(decomposed, 5)

    np.testing.assert_allclose(bucketed.trade_ofi[0], base[0] + base[1])
    np.testing.assert_allclose(bucketed.trade_ofi[1], base[2])
    np.testing.assert_allclose(bucketed.cancel_ofi[0], base[0] + 100 + base[1] + 100)
    np.testing.assert_allclose(bucketed.submit_ofi[1], base[2] + 200)
    np.testing.assert_allclose(bucketed.avg_bid_sizes[0], (base[0] + 300 + base[1] + 300) / 2)
    np.testing.assert_allclose(bucketed.avg_ask_sizes[1], base[2] + 400)
    assert bucketed.spread_avg[0] == 0.05
    assert bucketed.spread_avg[1] == 0.3
    assert bucketed.open_price[0] == 10.0
    assert bucketed.close_price[0] == 10.5
    assert bucketed.open_price[1] == 11.0
    assert bucketed.close_price[1] == 11.0
    assert np.isnan(bucketed.open_price[2])
