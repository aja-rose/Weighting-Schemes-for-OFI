from __future__ import annotations

import numpy as np

from conftest import daily_days, intraday_days

from src.v4.core import (
    CONTEMP_TARGETS,
    DAILY_CONTEMP_TARGETS,
    DAILY_TARGETS,
    SHORT_HORIZON_TARGETS,
    TARGETS,
)
from src.v4.data import (
    BUCKETS,
    BUCKET_MINUTES,
    INTRADAY_TARGET_BUCKETS,
    INTRADAY_TARGET_SPECS,
    _standardize_and_align,
)


def test_new_contemporaneous_targets_registered():
    for name in ("ret_same_5m", "ret_same_30m"):
        assert name in SHORT_HORIZON_TARGETS
    for name in ("ret_fwd_5m_bkt", "ret_fwd_15m_bkt", "ret_fwd_30m_bkt"):
        assert name in SHORT_HORIZON_TARGETS
    assert DAILY_CONTEMP_TARGETS == ("opcl_same",)
    assert set(CONTEMP_TARGETS) == {
        "ret_same_60s", "ret_same_5m", "ret_same_30m", "opcl_same",
    }
    for name in CONTEMP_TARGETS:
        assert name in TARGETS
    assert len(TARGETS) == len(set(TARGETS))


def test_daily_panel_has_same_day_contemporaneous_target():
    days = daily_days()
    panel = _standardize_and_align("PSA", days, "1d")
    frame = panel.frame
    assert "opcl_same" in frame.columns
    assert "entry_opcl_same" in frame.columns
    assert "exit_opcl_same" in frame.columns
    expected = (100.5 - 100.0) / 100.0
    assert np.isclose(frame["opcl_same"].iloc[0], expected)
    assert np.isclose(frame["entry_opcl_same"].iloc[0], 100.0)
    assert np.isclose(frame["exit_opcl_same"].iloc[0], 100.5)


def test_new_intraday_buckets_registered():
    assert "5min_intraday" in BUCKETS
    assert "30min_intraday" in BUCKETS
    assert BUCKET_MINUTES["5min_intraday"] == 5
    assert BUCKET_MINUTES["30min_intraday"] == 30
    assert {"1min", "5min_intraday", "30min_intraday"} <= set(INTRADAY_TARGET_BUCKETS)
    assert INTRADAY_TARGET_SPECS["5min_intraday"]["contemp"] == "ret_same_5m"
    assert INTRADAY_TARGET_SPECS["30min_intraday"]["contemp"] == "ret_same_30m"


def test_intraday_panel_emits_contemp_and_forward_for_5min():
    days = intraday_days()
    panel = _standardize_and_align("AAA", days, "5min_intraday")
    frame = panel.frame
    for col in ("ret_same_5m", "ret_fwd_5m_bkt", "ret_fwd_15m_bkt"):
        assert col in frame.columns, col
        assert f"entry_{col}" in frame.columns
        assert f"exit_{col}" in frame.columns
    sample = frame.iloc[0]
    assert np.isclose(
        sample["ret_same_5m"],
        sample["exit_ret_same_5m"] / sample["entry_ret_same_5m"] - 1.0,
    )
    assert frame["ret_fwd_5m_bkt"].notna().all()


def test_holding_period_labels_for_new_targets():
    from src.v4.pnl import _holding_period_label
    assert _holding_period_label("opcl_same") == "same-day open to close contemporaneous"
    assert _holding_period_label("ret_same_5m") == "same five-minute bucket contemporaneous"
    assert _holding_period_label("ret_same_30m") == "same thirty-minute bucket contemporaneous"
    assert _holding_period_label("ret_fwd_5m_bkt") == "next five-minute bucket"
    assert _holding_period_label("ret_fwd_15m_bkt") == "next three five-minute buckets"
    assert _holding_period_label("ret_fwd_30m_bkt") == "next thirty-minute bucket"


def test_cache_schema_version_bumped():
    from src.v4.data import CACHE_SCHEMA_VERSION
    assert CACHE_SCHEMA_VERSION >= 6
