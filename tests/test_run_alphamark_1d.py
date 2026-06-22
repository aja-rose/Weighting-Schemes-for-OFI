from __future__ import annotations

import json
import os
import subprocess
import types

import pytest

from src.v4.run_alphamark_1d import (
    ALPHAMARK_DIR,
    build_alphamark_env,
    run,
    write_alphamark_config,
)


def test_build_alphamark_env_points_at_export_and_output():
    env = build_alphamark_env(
        features_dir="/tmp/export", output_root="results/alphamark",
        interval_start="2020-01-01", interval_end="2020-12-31",
    )
    assert env["FP_FEATURES_DIR"] == "/tmp/export"
    assert env["FP_OUTPUT_ROOT"].endswith("results/alphamark")
    assert env["FP_INTERVAL_START"] == "2020-01-01"
    assert env["FP_INTERVAL_END"] == "2020-12-31"


def test_alphamark_dir_exists():
    assert os.path.isdir(ALPHAMARK_DIR)
    assert os.path.exists(os.path.join(ALPHAMARK_DIR, "main.py"))


def test_write_alphamark_config_disables_spy(tmp_path):
    path = write_alphamark_config(str(tmp_path))
    with open(path) as handle:
        cfg = json.load(handle)
    assert cfg["spy_ticker"] is None
    assert cfg["ccf_enable"] is False


def test_run_raises_on_subprocess_failure(tmp_path, monkeypatch):
    import pandas as pd

    import src.v4.run_alphamark_1d as mod

    (tmp_path / "panel_1d.npz").write_bytes(b"x")
    monkeypatch.setattr(mod, "load_panel", lambda p: types.SimpleNamespace(
        frame=pd.DataFrame({"target_date": ["2020-01-02"]})
    ))
    monkeypatch.setattr(mod, "export_daily_panel_to_alphamark", lambda *a, **k: None)
    monkeypatch.setattr(
        mod.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "boom traceback"),
    )
    with pytest.raises(RuntimeError, match="boom traceback"):
        run(str(tmp_path), str(tmp_path / "out"))


def test_run_forwards_explicit_predictions_csv(tmp_path, monkeypatch):
    import pandas as pd

    import src.v4.run_alphamark_1d as mod

    (tmp_path / "panel_1d.npz").write_bytes(b"x")
    captured = {}
    monkeypatch.setattr(mod, "load_panel", lambda p: types.SimpleNamespace(
        frame=pd.DataFrame({"target_date": ["2020-01-02"]})
    ))
    monkeypatch.setattr(
        mod, "export_daily_panel_to_alphamark",
        lambda panel, export_dir, predictions_csv=None: captured.update(
            predictions_csv=predictions_csv
        ),
    )
    monkeypatch.setattr(
        mod.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "ok", ""),
    )
    preds = tmp_path / "custom_preds.csv"
    preds.write_text("bucket_size,target,method,ticker,target_date,prediction\n")
    run(str(tmp_path), str(tmp_path / "out"), predictions_csv=str(preds))
    assert captured["predictions_csv"] == str(preds)


def test_run_defaults_predictions_csv_one_level_up(tmp_path, monkeypatch):
    import pandas as pd

    import src.v4.run_alphamark_1d as mod

    cache = tmp_path / "v4" / "cache"
    cache.mkdir(parents=True)
    (cache / "panel_1d.npz").write_bytes(b"x")
    captured = {}
    monkeypatch.setattr(mod, "load_panel", lambda p: types.SimpleNamespace(
        frame=pd.DataFrame({"target_date": ["2020-01-02"]})
    ))
    monkeypatch.setattr(
        mod, "export_daily_panel_to_alphamark",
        lambda panel, export_dir, predictions_csv=None: captured.update(
            predictions_csv=predictions_csv
        ),
    )
    monkeypatch.setattr(
        mod.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "ok", ""),
    )
    run(str(cache), str(tmp_path / "out"))
    assert captured["predictions_csv"] == str(tmp_path / "v4" / "locked_test_predictions.csv")
