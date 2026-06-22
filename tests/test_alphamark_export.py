from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from src.v4.alphamark_export import export_daily_panel_to_alphamark
from src.v4.core import DailyPanel


def _daily_panel():
    frame = pd.DataFrame({
        "ticker": ["A", "A", "B", "B"],
        "date": ["2020-01-02", "2020-01-03", "2020-01-02", "2020-01-03"],
        "target_date": ["2020-01-03", "2020-01-06", "2020-01-03", "2020-01-06"],
        "split": ["test"] * 4,
        "clcl": [0.001, -0.002, 0.0, 0.003],
        "clop": [0.0005, -0.001, 0.0, 0.001],
        "tm_opcl": [0.0003, -0.0008, 0.0, 0.0009],
        "opcl_same": [0.002, -0.001, 0.001, 0.002],
        "entry_clcl": [100.0, 101.0, 50.0, 51.0],
        "exit_clcl": [100.1, 100.8, 50.0, 51.15],
        "entry_clop": [100.0, 101.0, 50.0, 51.0],
        "exit_clop": [100.05, 100.9, 50.0, 51.05],
        "entry_tm_opcl": [100.0, 101.0, 50.0, 51.0],
        "exit_tm_opcl": [100.03, 100.92, 50.0, 51.045],
        "entry_opcl_same": [100.0, 101.0, 50.0, 51.0],
        "exit_opcl_same": [100.2, 100.9, 50.05, 51.1],
        "entry_spread": [0.02] * 4,
        "exit_spread": [0.02] * 4,
    })
    levels = {
        "trade": np.tile(np.arange(1.0, 11.0), (4, 1)),
        "cancel": np.tile(np.arange(1.0, 11.0), (4, 1)) * 0.5,
        "submit": np.tile(np.arange(1.0, 11.0), (4, 1)) * -0.5,
    }
    return DailyPanel(frame, levels, "1d")


def test_export_writes_one_pkl_per_target_date(tmp_path):
    panel = _daily_panel()
    out = export_daily_panel_to_alphamark(panel, str(tmp_path))
    files = sorted(glob.glob(os.path.join(out, "features_*.pkl")))
    assert len(files) == 2  # two distinct target_dates
    df = pd.read_pickle(files[0])
    assert any(c.startswith("pret_") for c in df.columns)
    assert any(c.startswith("fret_") for c in df.columns)
    assert any(c.startswith("betsize_") for c in df.columns)
    assert "ticker" in df.columns
    for name in ("fret_clcl", "fret_opcl_same"):
        assert name in df.columns
    assert "pret_trade" in df.columns
    assert np.isclose(
        df.loc[df["ticker"] == "A", "pret_trade"].iloc[0], np.arange(1.0, 11.0).sum()
    )


def test_export_falls_back_to_raw_only_without_predictions(tmp_path):
    panel = _daily_panel()
    out = export_daily_panel_to_alphamark(panel, str(tmp_path), predictions_csv=None)
    df = pd.read_pickle(sorted(glob.glob(os.path.join(out, "features_*.pkl")))[0])
    assert not any(c.startswith("pret_pred_") for c in df.columns)
    assert "pret_trade" in df.columns


def test_export_adds_fitted_predictions_when_present(tmp_path):
    panel = _daily_panel()
    preds = pd.DataFrame({
        "bucket_size": ["1d", "1d"], "target": ["clcl", "clcl"],
        "method": ["standard", "agent"], "ticker": ["A", "A"],
        "date": ["2020-01-02", "2020-01-02"],
        "target_date": ["2020-01-03", "2020-01-03"], "prediction": [0.01, 0.02],
    })
    pcsv = tmp_path / "preds.csv"
    preds.to_csv(pcsv, index=False)
    out = export_daily_panel_to_alphamark(
        panel, str(tmp_path / "exp"), predictions_csv=str(pcsv)
    )
    cols = set().union(*[
        set(pd.read_pickle(f).columns)
        for f in glob.glob(os.path.join(out, "features_*.pkl"))
    ])
    assert "pret_pred_standard" in cols
    assert "pret_pred_agent" in cols
