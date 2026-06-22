from __future__ import annotations

import numpy as np
import pandas as pd

from src.alphamark.pipeline.daily_stats import compute_daily_stats


def test_ppd_bps_is_ppd_times_1e4():
    df = pd.DataFrame({
        "ticker": ["A", "B", "C", "D"],
        "pret_x": [2.0, -1.0, 3.0, -0.5],
        "fret_y": [0.001, -0.002, 0.0005, 0.001],
        "betsize_equal": [1.0, 1.0, 1.0, 1.0],
    })
    stats = compute_daily_stats(
        df, signal_cols=["pret_x"], target_cols=["fret_y"],
        quantiles=[1.0], bet_size_cols=["betsize_equal"], type_quantile="cumulative",
    )
    ppd = stats["ppd"]["pret_x"]["qr_100"]["fret_y"]["betsize_equal"]
    ppd_bps = stats["ppd_bps"]["pret_x"]["qr_100"]["fret_y"]["betsize_equal"]
    assert np.isclose(ppd_bps, ppd * 1e4)


def test_ppd_bps_is_nan_when_notional_zero():
    df = pd.DataFrame({
        "ticker": ["A"], "pret_x": [1.0], "fret_y": [0.001], "betsize_equal": [0.0],
    })
    stats = compute_daily_stats(
        df, signal_cols=["pret_x"], target_cols=["fret_y"],
        quantiles=[1.0], bet_size_cols=["betsize_equal"],
    )
    val = stats["ppd_bps"]["pret_x"]["qr_100"]["fret_y"]["betsize_equal"]
    assert np.isnan(val)
