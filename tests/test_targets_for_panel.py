from __future__ import annotations

from conftest import daily_days

from src.v4.data import _standardize_and_align
from src.v4.experiment import _targets_for_panel


def test_daily_panel_targets_include_opcl_same():
    panel = _standardize_and_align("PSA", daily_days(), "1d")
    targets = _targets_for_panel(panel)
    assert "opcl_same" in targets
    for name in ("clop", "tm_opcl", "clcl"):
        assert name in targets
    # no short-horizon names leak into the daily panel
    assert "ret_fwd_60s" not in targets
