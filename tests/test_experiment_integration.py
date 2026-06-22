from __future__ import annotations

import pandas as pd

import src.v4.experiment as experiment
from conftest import daily_days, intraday_days
from src.v4.data import _standardize_and_align


def _panels():
    return {
        "1d": _standardize_and_align("AAA", daily_days(28), "1d"),
        "1min": _standardize_and_align("AAA", intraday_days(n=28, buckets=14), "1min"),
        "5min_intraday": _standardize_and_align(
            "AAA", intraday_days(n=28, buckets=14), "5min_intraday"
        ),
    }


def test_run_experiment_emits_bps_and_new_targets(tmp_path, monkeypatch):
    panels = _panels()
    monkeypatch.setattr(experiment, "build_or_load_panels", lambda *a, **k: panels)
    monkeypatch.setattr(
        experiment, "load_raw_trade_depth_audit", lambda *a, **k: pd.DataFrame()
    )
    config = experiment.V4Config(
        data_dirs={"AAA": "unused"},
        output_dir=str(tmp_path / "v4"), cache_dir=str(tmp_path / "v4" / "cache"),
    )
    tables = experiment.run_experiment(config, verbose=False)
    pnl = tables["pnl_results"]
    assert {"gross_bps", "net_bps", "notional"} <= set(pnl.columns)
    targets = set(tables["locked_test_results"]["target"])
    assert "opcl_same" in targets
    assert "ret_same_5m" in targets
