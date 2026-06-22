from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .universe import StockMeta


def load_stock_results(results_dir: str) -> dict[str, pd.DataFrame]:
    """Scan results directory for per-stock JSONs. Returns {ticker: results_df}."""
    results_path = Path(results_dir)
    stock_results = {}

    for json_file in sorted(results_path.glob("*_results.json")):
        ticker = json_file.stem.replace("_results", "")
        try:
            df = pd.read_json(json_file, orient="records")
            if not df.empty:
                stock_results[ticker] = df
        except (ValueError, json.JSONDecodeError):
            continue

    return stock_results


def pooled_oos_r2(stock_results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average OOS R² across stocks for each scheme."""
    all_rows = []
    for ticker, df in stock_results.items():
        for _, row in df.iterrows():
            all_rows.append({
                "ticker": ticker,
                "scheme": row.get("scheme", ""),
                "return_type": row.get("return_type", "contemp"),
                "oos_r2_combined": row.get("oos_r2_combined", np.nan),
            })

    if not all_rows:
        return pd.DataFrame()

    combined = pd.DataFrame(all_rows)
    grouped = combined.groupby(["scheme", "return_type"])["oos_r2_combined"]

    summary = grouped.agg(
        mean_r2="mean",
        std_r2="std",
        n_stocks="count",
    ).reset_index()

    return summary.sort_values("mean_r2", ascending=False).reset_index(drop=True)


def by_liquidity_summary(
    stock_results: dict[str, pd.DataFrame],
    liquidity_groups: dict[str, int],
) -> pd.DataFrame:
    """Group stocks by liquidity quartile, compute mean OOS R² per group x scheme."""
    all_rows = []
    for ticker, df in stock_results.items():
        q = liquidity_groups.get(ticker, 0)
        for _, row in df.iterrows():
            all_rows.append({
                "ticker": ticker,
                "liquidity_q": q,
                "scheme": row.get("scheme", ""),
                "return_type": row.get("return_type", "contemp"),
                "oos_r2_combined": row.get("oos_r2_combined", np.nan),
            })

    if not all_rows:
        return pd.DataFrame()

    combined = pd.DataFrame(all_rows)
    grouped = combined.groupby(
        ["liquidity_q", "scheme", "return_type"]
    )["oos_r2_combined"]

    summary = grouped.agg(
        mean_r2="mean",
        std_r2="std",
        n_stocks="count",
    ).reset_index()

    return summary.sort_values(
        ["liquidity_q", "mean_r2"], ascending=[True, False]
    ).reset_index(drop=True)


def generate_results_tables(
    results_dir: str,
    universe: list[StockMeta],
) -> dict[str, pd.DataFrame]:
    """
    Master function: load all results, compute pooled, by-liquidity,
    and per-stock tables.
    """
    stock_results = load_stock_results(results_dir)

    if not stock_results:
        return {
            "pooled": pd.DataFrame(),
            "by_liquidity": pd.DataFrame(),
            "per_stock": pd.DataFrame(),
        }

    pooled_df = pooled_oos_r2(stock_results)

    liquidity_groups = {s.ticker: s.liquidity_quartile for s in universe}
    liquidity_df = by_liquidity_summary(stock_results, liquidity_groups)

    per_stock_rows = []
    for ticker, df in stock_results.items():
        if df.empty:
            continue
        best = df.sort_values("oos_r2_combined", ascending=False).iloc[0]
        per_stock_rows.append({
            "ticker": ticker,
            "best_scheme": best.get("scheme", ""),
            "best_return_type": best.get("return_type", ""),
            "best_r2": best.get("oos_r2_combined", np.nan),
            "n_schemes_evaluated": len(df),
        })
    per_stock_df = pd.DataFrame(per_stock_rows)

    return {
        "pooled": pooled_df,
        "by_liquidity": liquidity_df,
        "per_stock": per_stock_df,
    }
