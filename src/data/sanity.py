from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import MARKET_CLOSE_SEC, MARKET_OPEN_SEC, N_LEVELS
from .decompose import DecomposedDay, _map_price_to_level
from .loader import RawDay


def _finite_spreads(raw: RawDay) -> np.ndarray:
    best_bid = raw.bid_prices[:, 0].astype(np.float64)
    best_ask = raw.ask_prices[:, 0].astype(np.float64)
    valid = (best_bid > 0) & (best_ask > 0) & (best_ask < 9_999_999_999)
    return best_ask[valid] - best_bid[valid]


def _hidden_execution_mapping_counts(
    raw: RawDay,
    n_levels: int = N_LEVELS,
) -> dict[str, int]:
    hidden_indices = np.where(raw.event_types == 5)[0]
    mapped = 0
    for idx in hidden_indices:
        pre = idx - 1 if idx > 0 else idx
        price = int(raw.prices[idx])
        direction = int(raw.directions[idx])
        if direction == 1:
            level = _map_price_to_level(price, raw.bid_prices[pre], n_levels)
        else:
            level = _map_price_to_level(price, raw.ask_prices[pre], n_levels)
        if level >= 0:
            mapped += 1
    count = int(len(hidden_indices))
    return {
        "hidden_exec_count": count,
        "hidden_exec_mapped_to_visible_level_count": int(mapped),
        "hidden_exec_unmapped_count": int(count - mapped),
    }


def sanity_check_raw_day(raw: RawDay, n_levels: int = N_LEVELS) -> dict[str, Any]:
    best_bid = raw.bid_prices[:, 0]
    best_ask = raw.ask_prices[:, 0]
    has_bid = best_bid > 0
    has_ask = (best_ask > 0) & (best_ask < 9_999_999_999)
    has_both = has_bid & has_ask
    crossed_or_locked = has_both & (best_bid >= best_ask)
    spreads = _finite_spreads(raw) / 10_000.0

    ask_occupied = (raw.ask_prices > 0) & (raw.ask_prices < 9_999_999_999)
    bid_occupied = raw.bid_prices > 0
    mid = np.full(len(raw.timestamps), np.nan)
    mid[has_both] = (best_bid[has_both] + best_ask[has_both]) / 2.0 / 10_000.0
    mid_changes = np.abs(np.diff(mid[~np.isnan(mid)]))

    event_counts = Counter(map(int, raw.event_types))
    metadata = getattr(raw, "reconstruction_metadata", {})
    rth = (raw.timestamps >= MARKET_OPEN_SEC) & (raw.timestamps < MARKET_CLOSE_SEC)
    row: dict[str, Any] = {
        "ticker": raw.ticker,
        "date": raw.date,
        "n_rows": int(len(raw.timestamps)),
        "regular_hours_rows": int(np.sum(rth)),
        "min_timestamp": float(np.min(raw.timestamps)) if len(raw.timestamps) else np.nan,
        "max_timestamp": float(np.max(raw.timestamps)) if len(raw.timestamps) else np.nan,
        "covers_market_open": bool(np.any(raw.timestamps <= MARKET_OPEN_SEC)),
        "covers_market_close": bool(np.any(raw.timestamps >= MARKET_CLOSE_SEC)),
        "rows_before_regular_hours": int(np.sum(raw.timestamps < MARKET_OPEN_SEC)),
        "rows_after_regular_hours": int(np.sum(raw.timestamps >= MARKET_CLOSE_SEC)),
        "crossed_or_locked_book_fraction": (
            float(np.mean(crossed_or_locked)) if len(crossed_or_locked) else 0.0
        ),
        "negative_size_count": int(
            np.sum(raw.sizes < 0)
            + np.sum(raw.ask_sizes < 0)
            + np.sum(raw.bid_sizes < 0)
        ),
        "missing_best_side_fraction": (
            float(np.mean(~has_both)) if len(has_both) else 0.0
        ),
        "ask_all_10_fraction": float(np.mean(np.sum(ask_occupied, axis=1) >= n_levels)),
        "bid_all_10_fraction": float(np.mean(np.sum(bid_occupied, axis=1) >= n_levels)),
        "ask_avg_occupied_levels": float(np.mean(np.sum(ask_occupied, axis=1))),
        "bid_avg_occupied_levels": float(np.mean(np.sum(bid_occupied, axis=1))),
        "median_spread": float(np.median(spreads)) if len(spreads) else np.nan,
        "p95_spread": float(np.percentile(spreads, 95)) if len(spreads) else np.nan,
        "p99_spread": float(np.percentile(spreads, 99)) if len(spreads) else np.nan,
        "max_spread": float(np.max(spreads)) if len(spreads) else np.nan,
        "median_abs_midprice_change": (
            float(np.median(mid_changes)) if len(mid_changes) else np.nan
        ),
        "p99_abs_midprice_change": (
            float(np.percentile(mid_changes, 99)) if len(mid_changes) else np.nan
        ),
        "package_warning_count": int(metadata.get("package_warning_count", 0)),
        "skipped_reconstruction_rows": int(
            metadata.get("skipped_reconstruction_rows", 0)
        ),
        "failed_reconstruction_rows": int(metadata.get("failed_reconstruction_rows", 0)),
    }
    for event_type in range(1, 8):
        row[f"event_type_{event_type}_count"] = int(event_counts.get(event_type, 0))
    row.update(_hidden_execution_mapping_counts(raw, n_levels))
    row["warning_flags"] = ",".join(_warning_flags(row))
    return row


def sanity_check_decomposed_day(
    raw: RawDay,
    decomposed: DecomposedDay,
    n_levels: int = N_LEVELS,
) -> dict[str, Any]:
    del raw, n_levels
    n = len(decomposed.timestamps)
    if n == 0:
        return {
            "trade_nonzero_event_fraction": 0.0,
            "cancel_nonzero_event_fraction": 0.0,
            "submit_nonzero_event_fraction": 0.0,
            "trade_ofi_sum": 0.0,
            "cancel_ofi_sum": 0.0,
            "submit_ofi_sum": 0.0,
            "trade_ofi_abs_sum": 0.0,
            "cancel_ofi_abs_sum": 0.0,
            "submit_ofi_abs_sum": 0.0,
        }
    return {
        "trade_nonzero_event_fraction": float(
            np.mean(np.any(decomposed.trade_ofi != 0, axis=1))
        ),
        "cancel_nonzero_event_fraction": float(
            np.mean(np.any(decomposed.cancel_ofi != 0, axis=1))
        ),
        "submit_nonzero_event_fraction": float(
            np.mean(np.any(decomposed.submit_ofi != 0, axis=1))
        ),
        "trade_ofi_sum": float(np.sum(decomposed.trade_ofi)),
        "cancel_ofi_sum": float(np.sum(decomposed.cancel_ofi)),
        "submit_ofi_sum": float(np.sum(decomposed.submit_ofi)),
        "trade_ofi_abs_sum": float(np.sum(np.abs(decomposed.trade_ofi))),
        "cancel_ofi_abs_sum": float(np.sum(np.abs(decomposed.cancel_ofi))),
        "submit_ofi_abs_sum": float(np.sum(np.abs(decomposed.submit_ofi))),
    }


def combined_sanity_row(
    raw: RawDay,
    decomposed: DecomposedDay | None = None,
    n_levels: int = N_LEVELS,
) -> dict[str, Any]:
    row = sanity_check_raw_day(raw, n_levels)
    if decomposed is not None:
        row.update(sanity_check_decomposed_day(raw, decomposed, n_levels))
    return row


def write_sanity_reports(
    rows: list[dict[str, Any]],
    output_dir: str | Path = "results/reconstruction_sanity",
) -> None:
    if not rows:
        return
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    daily = pd.DataFrame(rows)
    daily.to_csv(out / "reconstruction_sanity_daily.csv", index=False)

    numeric_cols = daily.select_dtypes(include=[np.number]).columns
    summary = daily.groupby("ticker", dropna=False)[numeric_cols].mean().reset_index()
    summary.to_csv(out / "reconstruction_sanity_summary.csv", index=False)


def _warning_flags(row: dict[str, Any]) -> list[str]:
    flags = []
    if row["crossed_or_locked_book_fraction"] > 0.001:
        flags.append("crossed_or_locked_book_fraction")
    if row["negative_size_count"] > 0:
        flags.append("negative_size_count")
    if row["missing_best_side_fraction"] > 0.01:
        flags.append("missing_best_side_fraction")
    if row["regular_hours_rows"] == 0:
        flags.append("regular_hours_rows")
    if row["package_warning_count"] > 0:
        flags.append("package_warning_count")
    median = row.get("median_spread")
    p99 = row.get("p99_spread")
    if median and not np.isnan(median) and p99 > 20 * median:
        flags.append("p99_spread")
    return flags
