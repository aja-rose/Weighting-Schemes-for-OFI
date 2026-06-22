"""Run the alphamark standalone pipeline on the V4 1-day panel.

Usage:
    python3 -m src.v4.run_alphamark_1d \
        --cache-dir results/v4/cache \
        --output-root results/alphamark

alphamark is a standalone CLI (non-package imports), so it is invoked as a
subprocess with cwd set to its own directory and configured via FP_* env vars.
It has no env hook for the SPY market proxy, so we disable market_corr/CCF via
an FP_CONFIG JSON (the LOBSTER universe has no index proxy).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .alphamark_export import export_daily_panel_to_alphamark
from .data import load_panel

REPO_ROOT = Path(__file__).resolve().parents[2]
ALPHAMARK_DIR = str(REPO_ROOT / "src" / "alphamark")


def write_alphamark_config(output_root: str) -> str:
    """Disable the SPY market proxy + CCF (no index in the LOBSTER universe)."""
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "alphamark_fp_config.json"
    path.write_text(json.dumps({"spy_ticker": None, "ccf_enable": False}), encoding="ascii")
    return str(path)


def build_alphamark_env(
    features_dir: str,
    output_root: str,
    interval_start: str,
    interval_end: str,
    config_path: str | None = None,
) -> dict:
    env = dict(os.environ)
    env["FP_FEATURES_DIR"] = features_dir
    env["FP_OUTPUT_ROOT"] = str(Path(output_root).resolve())
    env["FP_INTERVAL_START"] = interval_start
    env["FP_INTERVAL_END"] = interval_end
    if config_path:
        env["FP_CONFIG"] = config_path
    env["PYTHONPATH"] = ALPHAMARK_DIR + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run(cache_dir: str, output_root: str, predictions_csv: str | None = None) -> int:
    panel_path = Path(cache_dir) / "panel_1d.npz"
    if not panel_path.exists():
        raise FileNotFoundError(
            f"1-day panel not found at {panel_path}; run the V4 experiment first."
        )
    panel = load_panel(panel_path)
    export_dir = str(Path(output_root).resolve() / "features")
    # The experiment writes locked_test_predictions.csv next to its outputs. The
    # default cache layout nests cache_dir under output_dir, so the predictions
    # file is one level up from the cache; allow an explicit override for
    # non-default layouts. Warn (rather than silently fall back to raw-only
    # signals) when the file is missing so the loss of pret_pred_* is visible.
    if predictions_csv is None:
        predictions_csv = str(Path(cache_dir).parent / "locked_test_predictions.csv")
    if not Path(predictions_csv).exists():
        print(
            f"[alphamark 1d] predictions CSV not found at {predictions_csv}; "
            "exporting raw-OFI signals only (no pret_pred_<method>). "
            "Pass --predictions-csv to point at the experiment's "
            "locked_test_predictions.csv."
        )
    export_daily_panel_to_alphamark(
        panel, export_dir, predictions_csv=predictions_csv
    )
    dates = panel.frame["target_date"].astype(str)
    config_path = write_alphamark_config(output_root)
    env = build_alphamark_env(
        features_dir=export_dir, output_root=output_root,
        interval_start=str(dates.min()), interval_end=str(dates.max()),
        config_path=config_path,
    )
    proc = subprocess.run(
        [sys.executable, "main.py"], cwd=ALPHAMARK_DIR, env=env,
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"alphamark failed (rc={proc.returncode}).\n"
            f"STDERR tail:\n{proc.stderr[-2000:]}"
        )
    print(proc.stdout[-2000:])
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="alphamark 1-day markout pass")
    parser.add_argument("--cache-dir", default="results/v4/cache")
    parser.add_argument("--output-root", default="results/alphamark")
    parser.add_argument(
        "--predictions-csv",
        default=None,
        help="Path to the experiment's locked_test_predictions.csv (for the "
        "fitted pret_pred_<method> signal). Defaults to the file one level up "
        "from --cache-dir. If absent, raw-OFI signals only.",
    )
    args = parser.parse_args()
    raise SystemExit(run(args.cache_dir, args.output_root, args.predictions_csv))


if __name__ == "__main__":
    main()
