from __future__ import annotations

import pandas as pd

from src.v4.experiment import _write_disclosure, _write_summary


def _tables():
    test = pd.DataFrame({
        "bucket_size": ["1d", "1d"],
        "target": ["clcl", "opcl_same"],
        "method": ["standard", "standard"],
        "triplet": ["trade_l1|equal|equal", "trade_l1|equal|equal"],
        "test_r2": [-0.01, 0.42],
        "trade_count": [10, 12],
    })
    pnl = pd.DataFrame({
        "bucket_size": ["1d", "1d"],
        "target": ["clcl", "opcl_same"],
        "method": ["standard", "standard"],
        "triplet": ["trade_l1|equal|equal", "trade_l1|equal|equal"],
        "gross_pnl": [0.5, 0.7], "net_pnl": [0.2, 0.4],
        "gross_bps": [50.0, 70.0], "net_bps": [20.0, 40.0],
        "notional": [1000.0, 1000.0], "trade_count": [10, 12],
    })
    return {"locked_test_results": test, "pnl_results": pnl, "bootstrap_pnl": pd.DataFrame()}


def test_summary_leads_with_r2_and_reports_bps(tmp_path):
    _write_summary(tmp_path, _tables())
    text = (tmp_path / "SUMMARY.md").read_text()
    assert "## Headline results (OOS R-squared)" in text
    assert "## Robustness: economic significance" in text
    assert "bps" in text
    assert "$" not in text  # no dollar PnL in the summary anymore
    assert "contemporaneous" in text.lower()


def test_disclosure_flags_contemporaneous_and_bps(tmp_path):
    _write_disclosure(tmp_path)
    text = (tmp_path / "DISCLOSURE.md").read_text()
    assert "contemporaneous" in text.lower()
    assert "not a tradeable forecast" in text.lower()
    assert "basis points" in text.lower()
