from __future__ import annotations

import numpy as np

from conftest import one_trade_daily_panel

from src.v4.pnl import evaluate_pnl, pnl_contributions


def test_evaluate_pnl_reports_per_notional_bps():
    panel = one_trade_daily_panel()
    predictions = np.array([1.0])  # forces a long
    metrics = evaluate_pnl(panel, "clcl", predictions, 0.5, -0.5, 0.0, 0.0, 0.0)
    assert "net_bps" in metrics
    assert "gross_bps" in metrics
    assert "notional" in metrics
    # gross dollar PnL 0.50 on notional 100 -> 50 bps; no costs -> net == gross
    assert np.isclose(metrics["gross_bps"], 50.0)
    assert np.isclose(metrics["net_bps"], 50.0)


def test_contributions_have_notional_column():
    panel = one_trade_daily_panel()
    contrib = pnl_contributions(panel, "clcl", np.array([1.0]), 0.5, -0.5, 0.0, 0.0, 0.0)
    assert "notional" in contrib.columns
    assert np.isclose(contrib["notional"].iloc[0], 100.0)


def test_no_trade_path_yields_zero_bps():
    panel = one_trade_daily_panel()
    # prediction between thresholds -> no position taken
    metrics = evaluate_pnl(panel, "clcl", np.array([0.0]), 0.5, -0.5, 1.0, 0.003, 0.0)
    assert metrics["trade_count"] == 0
    assert metrics["net_bps"] == 0.0
    assert metrics["notional"] == 0.0
