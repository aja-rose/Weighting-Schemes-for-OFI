"""Diagnose one-minute trade-OFI dimensionality without touching test dates."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (
    MARKET_CLOSE_SEC,
    MARKET_OPEN_SEC,
    N_LEVELS,
    TRADE_EVENTS,
)
from src.data.loader import discover_trading_days, load_lobster_day


OUTPUT_CSV = ROOT / "presentation_prep" / "trade_level_diagnostics.csv"
OUTPUT_MD = ROOT / "presentation_prep" / "trade_diagnostics_summary.md"
DEVELOPMENT_END = "2016-10-18"
TICKER_DIRS = {
    "PSA": ROOT / "LOBSTER_Sample" / "_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10",
    "TFX": ROOT / "LOBSTER_Sample" / "_data_dwn_32_321__TFX_2016-01-01_2016-12-31_10",
}


def _one_minute_trade_ofi(raw) -> np.ndarray:
    """Vectorized trade-only equivalent of decomposition plus one-minute bucketing."""
    n_buckets = (MARKET_CLOSE_SEC - MARKET_OPEN_SEC) // 60
    result = np.zeros((n_buckets, N_LEVELS), dtype=float)

    event_idx = np.flatnonzero(
        (raw.timestamps >= MARKET_OPEN_SEC)
        & (raw.timestamps < MARKET_CLOSE_SEC)
        & np.isin(raw.event_types, TRADE_EVENTS)
    )
    if len(event_idx) == 0:
        return result

    pre_idx = np.maximum(event_idx - 1, 0)
    directions = raw.directions[event_idx]
    prices = raw.prices[event_idx]
    book_prices = np.where(
        (directions == 1)[:, None],
        raw.bid_prices[pre_idx],
        raw.ask_prices[pre_idx],
    )
    matches = book_prices == prices[:, None]
    mapped = matches.any(axis=1)
    levels = matches.argmax(axis=1)
    buckets = ((raw.timestamps[event_idx] - MARKET_OPEN_SEC) // 60).astype(int)
    signed_sizes = np.where(
        directions == 1,
        -raw.sizes[event_idx],
        raw.sizes[event_idx],
    )
    np.add.at(result, (buckets[mapped], levels[mapped]), signed_sizes[mapped])
    return result


def _load_development_trade_matrix(ticker: str, data_dir: Path) -> np.ndarray:
    matrices = []
    for date, msg_path, book_path in discover_trading_days(str(data_dir), ticker):
        if date > DEVELOPMENT_END:
            continue
        raw = load_lobster_day(msg_path, book_path, N_LEVELS)
        matrices.append(_one_minute_trade_ofi(raw))
    if not matrices:
        raise RuntimeError(f"No development-period data found for {ticker}")
    return np.vstack(matrices)


def _diagnostic_rows(ticker: str, matrix: np.ndarray) -> list[dict]:
    variances = np.var(matrix, axis=0)
    nonconstant = variances > 0
    rank = int(np.linalg.matrix_rank(matrix))
    corr = np.full((N_LEVELS, N_LEVELS), np.nan)
    if np.sum(nonconstant) >= 2:
        idx = np.flatnonzero(nonconstant)
        corr[np.ix_(idx, idx)] = np.corrcoef(matrix[:, idx], rowvar=False)
    elif np.sum(nonconstant) == 1:
        idx = np.flatnonzero(nonconstant)
        corr[idx[0], idx[0]] = 1.0

    rows = []
    for level in range(N_LEVELS):
        row = {
            "ticker": ticker,
            "level": level + 1,
            "n_observations": len(matrix),
            "nonzero_count": int(np.count_nonzero(matrix[:, level])),
            "nonzero_pct": float(100 * np.count_nonzero(matrix[:, level]) / len(matrix)),
            "variance": float(variances[level]),
            "column_rank": int(variances[level] > 0),
            "matrix_rank": rank,
        }
        for other in range(N_LEVELS):
            row[f"corr_level_{other + 1}"] = corr[level, other]
        rows.append(row)
    return rows


def _write_summary(df: pd.DataFrame) -> None:
    lines = [
        "# Trade-Level Diagnostics",
        "",
        (
            "Scope: raw one-minute trade OFI for PSA and TFX through "
            f"{DEVELOPMENT_END}, the end of the validation period. "
            "No later raw dates or test-result artifacts were accessed."
        ),
        "",
    ]
    for ticker, ticker_df in df.groupby("ticker", sort=True):
        active = ticker_df.loc[ticker_df["variance"] > 0, "level"].tolist()
        rank = int(ticker_df["matrix_rank"].iloc[0])
        lines.extend([
            f"## {ticker}",
            "",
            f"- One-minute observations: {int(ticker_df['n_observations'].iloc[0]):,}.",
            f"- Trade-OFI matrix rank: **{rank}**.",
            f"- Nonconstant levels: **{active}**.",
            (
                "- Levels 2-10 are "
                + ("all constant zero." if active == [1] else "not all constant zero.")
            ),
            "",
        ])

    all_level_one = all(
        group.loc[group["variance"] > 0, "level"].tolist() == [1]
        and int(group["matrix_rank"].iloc[0]) == 1
        for _, group in df.groupby("ticker")
    )
    lines.extend([
        "## Conclusion",
        "",
        (
            "Yes. The identical trade-only R-squared values are mathematically "
            "explained by rank-1, level-1-only trade features. Every weighting "
            "scheme produces a scalar multiple of the same level-1 series, and "
            "the downstream OLS absorbs that scalar."
            if all_level_one else
            "No. The observed ranks and active levels do not establish a "
            "rank-1, level-1-only mathematical explanation."
        ),
        "",
        "The full per-level variances, nonzero rates, ranks, and correlations are in "
        "`trade_level_diagnostics.csv`.",
        "",
    ])
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = []
    for ticker, data_dir in TICKER_DIRS.items():
        matrix = _load_development_trade_matrix(ticker, data_dir)
        rows.extend(_diagnostic_rows(ticker, matrix))
    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(OUTPUT_CSV, index=False)
    _write_summary(diagnostics)


if __name__ == "__main__":
    main()
