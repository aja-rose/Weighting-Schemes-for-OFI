"""Export a V4 daily (1d) panel into the per-day PKL schema alphamark consumes.

alphamark (src/alphamark/) discovers columns by regex: signals ^pret_, targets
^fret_, bet sizes ^betsize_. It expects one DataFrame per trading day. We key
files by target_date so each file is a cross-section of tickers for that day.

The "signal" for the 1-day markout analysis is the summed standardized OFI per
signal type (trade/cancel/submit) plus their combined sum. Its sign gives trade
direction; |signal| ranks the quantile portfolios. Optionally, the fitted
second-stage close-to-close (clcl) prediction per search method is joined in as
pret_pred_<method> (the paper's actual model object). Targets are the V4 daily
markout returns (clcl/clop/tm_opcl) plus the contemporaneous opcl_same.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .core import DAILY_CONTEMP_TARGETS, DAILY_TARGETS, SIGNALS

EXPORT_TARGETS = DAILY_TARGETS + DAILY_CONTEMP_TARGETS


def export_daily_panel_to_alphamark(
    panel, output_dir: str, predictions_csv: str | None = None
) -> str:
    """Write features_<YYYYMMDD>.pkl files and return the directory path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    frame = panel.frame
    base = pd.DataFrame({
        "ticker": frame["ticker"].astype(str).to_numpy(),
        "date": frame["target_date"].astype(str).to_numpy(),
    })
    # Per-signal summed standardized OFI (sum over the 10 levels).
    combined = np.zeros(len(frame))
    for signal in SIGNALS:
        summed = np.sum(panel.levels[signal], axis=1)
        base[f"pret_{signal}"] = summed
        combined = combined + summed
    base["pret_ofi_combined"] = combined
    # Targets -> fret_* (alphamark target contract).
    for target in EXPORT_TARGETS:
        if target in frame.columns:
            base[f"fret_{target}"] = frame[target].to_numpy(dtype=float)
    # Equal bet size (unit notional per instrument).
    base["betsize_equal"] = 1.0

    # Optional fitted-model signal: the clcl-trained prediction per method, joined
    # as pret_pred_<method>. Filtered to 1d/clcl BEFORE pivoting to keep it small.
    # Falls back to raw-OFI signals only when the file or columns are absent.
    if predictions_csv is not None and Path(predictions_csv).exists():
        preds = pd.read_csv(predictions_csv)
        needed = {"bucket_size", "target", "method", "ticker", "target_date", "prediction"}
        sub = (
            preds[(preds["bucket_size"] == "1d") & (preds["target"] == "clcl")]
            if needed.issubset(preds.columns) else preds.iloc[0:0]
        )
        if not sub.empty:
            wide = sub.pivot_table(
                index=["ticker", "target_date"], columns="method",
                values="prediction", aggfunc="mean",
            ).reset_index()
            wide.columns = [
                c if c in ("ticker", "target_date") else f"pret_pred_{c}"
                for c in wide.columns
            ]
            wide["target_date"] = wide["target_date"].astype(str)
            base = base.merge(
                wide, left_on=["ticker", "date"],
                right_on=["ticker", "target_date"], how="left",
            ).drop(columns=["target_date"], errors="ignore")
        else:
            print("[alphamark export] no 1d/clcl predictions found; raw OFI signals only")

    for target_date, day_df in base.groupby("date"):
        stamp = str(target_date).replace("-", "")
        day_df.reset_index(drop=True).to_pickle(out / f"features_{stamp}.pkl")
    return str(out)
