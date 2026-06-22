"""
End-to-end pipeline runner for the OFI weighting schemes project.

Runs the full evaluation suite for the OFI weighting schemes project:
  - All 6 bucket sizes (1min, 5min, 10min, 15min, 30min, 1d)
  - Contemporaneous + markout returns (CLCL, CLOP, tm_OPCL for daily)
  - Approach A horse race across all schemes
  - Stratification (time of day, liquidity quartile, volatility regime)
  - Statistical tests (pairwise DM, Model Confidence Set)
  - Agentic orchestrator (dry-run or live)
  - Ablation baselines (random, grid, Bayesian)
  - PnL analysis for top schemes

Usage:
    python3 -m src.run_pipeline
    python3 -m src.run_pipeline --data-dir /path/to/LOBSTER --skip-ablation
"""
from __future__ import annotations


import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BUCKET_SIZES, BUCKET_MINUTES, ZSCORE_WINDOW_ROBUST
from .data.loader import (
    discover_trading_days,
    discover_trading_days_7z,
    load_lobster_day,
    load_lobster_or_reconstructed_day_7z,
)
from .data.decompose import decompose_day
from .data.bucket import bucket_all_days
from .data.returns import compute_intraday_returns, compute_markout_returns
from .data.standardize import rolling_zscore
from .data.split import temporal_split, DataSplit
from .schemes import get_all_schemes
from .schemes.base import WeightingScheme
from .eval.approach_a import (
    run_horse_race, run_horse_race_best_combo, evaluate_approach_a,
    ApproachAResult,
)
from .eval.statistical_tests import pairwise_dm_tests, model_confidence_set
from .eval.stratification import run_stratified_horse_race
from .eval.pnl import run_pnl_analysis
from .multi.universe import load_universe, build_sector_map, build_liquidity_groups
from .eval.cross_impact import run_cross_impact_analysis
from .eval.estimation_specs import compare_estimation_specs

warnings.filterwarnings("ignore")

_DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "LOBSTER_Data"
)


def _section(title: str) -> None:
    print(f"\n{'=' * 80}")
    print(f"  {title}")
    print(f"{'=' * 80}")


def _load_and_decompose(data_dir: str, verbose: bool) -> list:
    from .multi.runner import _is_7z_layout

    use_7z = _is_7z_layout(data_dir)
    trading_days = (
        discover_trading_days_7z(data_dir)
        if use_7z
        else discover_trading_days(data_dir)
    )
    if verbose:
        print(f"  Discovered {len(trading_days)} trading days")

    raws = []
    for i, day in enumerate(trading_days):
        if use_7z:
            date_str, archive_path = day
            ticker = Path(archive_path).stem
            raws.append(load_lobster_or_reconstructed_day_7z(
                archive_path, ticker, date_str
            ))
        else:
            _, msg, book = day
            raws.append(load_lobster_day(msg, book))
        if verbose and (i + 1) % 50 == 0:
            print(f"  Loaded {i + 1}/{len(trading_days)}")

    decomposed = [decompose_day(r) for r in raws]
    if verbose:
        print(f"  Decomposed {len(decomposed)} days")

    return decomposed


def _compute_train_end_date(bucketed: list, ratio: float = 0.6) -> str:
    """Compute the training-period end date from bucketed days."""
    unique_dates = sorted(set(d.date for d in bucketed))
    n = len(unique_dates)
    return unique_dates[int(n * ratio) - 1]


def _build_split(decomposed: list, bucket_size: str, verbose: bool) -> DataSplit:
    bucketed = bucket_all_days(decomposed, bucket_size)
    total_buckets = sum(d.n_buckets for d in bucketed)

    is_daily = BUCKET_MINUTES[bucket_size] is None
    contemp, fwd = compute_intraday_returns(bucketed)
    markout = compute_markout_returns(bucketed) if is_daily else None

    train_end = _compute_train_end_date(bucketed)
    features = rolling_zscore(
        bucketed, contemp, fwd, markout=markout, train_end_date=train_end)
    split = temporal_split(features, split_ratios=(0.6, 0.2, 0.2))

    if verbose:
        print(f"  {bucket_size}: {total_buckets} buckets, "
              f"train={len(split.train_dates)}d, "
              f"val={len(split.val_dates)}d, "
              f"test={len(split.test_dates)}d")

    return split


def _run_horse_race_for_bucket(
    split: DataSplit,
    schemes: list[WeightingScheme],
    bucket_size: str,
    verbose: bool,
) -> tuple[pd.DataFrame, list[ApproachAResult]]:
    is_daily = BUCKET_MINUTES[bucket_size] is None
    return_types = ["contemp", "forward"]
    if is_daily and split.train.clcl is not None:
        return_types.extend(["clcl", "clop", "tm_opcl"])

    df = run_horse_race(split, schemes, bucket_size, return_types=return_types)

    # Collect ApproachAResult objects for statistical tests
    results = []
    for scheme in schemes:
        try:
            r = evaluate_approach_a(split, scheme, return_type="contemp")
            results.append(r)
        except (ValueError, np.linalg.LinAlgError, NotImplementedError):
            continue

    if verbose:
        contemp = df[df["return_type"] == "contemp"].sort_values(
            "oos_r2_combined", ascending=False
        )
        print(f"\n  {'Scheme':<25} {'Trade':>8} {'Cancel':>8} "
              f"{'Submit':>8} {'Combined':>10}")
        print(f"  {'-' * 63}")
        for _, r in contemp.iterrows():
            print(f"  {r['scheme']:<25} {r['oos_r2_trade']:>8.4f} "
                  f"{r['oos_r2_cancel']:>8.4f} {r['oos_r2_submit']:>8.4f} "
                  f"{r['oos_r2_combined']:>10.4f}")

        for rt in return_types:
            if rt == "contemp":
                continue
            sub = df[df["return_type"] == rt].sort_values(
                "oos_r2_combined", ascending=False
            )
            print(f"\n  Markout: {rt.upper()}")
            for _, r in sub.iterrows():
                print(f"  {r['scheme']:<25} {r['oos_r2_combined']:>10.4f}")

    return df, results


def _run_statistical_tests(
    results: list[ApproachAResult],
    bucket_size: str,
    verbose: bool,
) -> tuple[pd.DataFrame, dict]:
    dm_df = pairwise_dm_tests(results, alpha=0.05)
    mcs = model_confidence_set(results, alpha=0.10, n_bootstrap=500, seed=42)

    if verbose:
        sig = dm_df[dm_df["significant"]]
        print(f"\n  Pairwise DM: {len(sig)}/{len(dm_df)} pairs significant "
              f"(Bonferroni 5%)")
        print(f"  MCS (alpha=0.10): {mcs['mcs_members']}")
        if mcs["elimination_order"]:
            print(f"  Elimination: ", end="")
            print(" → ".join(
                f"{n} (p={p:.3f})" for n, p in mcs["elimination_order"]
            ))

    return dm_df, mcs


def _run_stratification(
    split: DataSplit,
    schemes: list[WeightingScheme],
    bucket_size: str,
    verbose: bool,
) -> dict[str, pd.DataFrame]:
    strata = {}
    is_daily = BUCKET_MINUTES[bucket_size] is None

    for col in ["time_of_day", "liquidity_q", "volatility_q"]:
        if is_daily and col == "time_of_day":
            continue
        df = run_stratified_horse_race(split, schemes, col, return_type="contemp")
        strata[col] = df

        if verbose and not df.empty:
            strata_cols = [c for c in df.columns
                          if c.startswith(f"oos_r2_{col}_")]
            top = df.sort_values("oos_r2_combined", ascending=False).head(3)
            print(f"\n  Stratified by {col} (top 3 schemes):")
            display_cols = ["scheme", "oos_r2_combined"] + strata_cols
            for _, r in top.iterrows():
                vals = "  ".join(f"{r[c]:>6.4f}" for c in strata_cols)
                print(f"    {r['scheme']:<25} combined={r['oos_r2_combined']:.4f}  "
                      f"{vals}")

    return strata


def _run_pnl(
    split: DataSplit,
    schemes: list[WeightingScheme],
    verbose: bool,
) -> tuple[pd.DataFrame, list]:
    df, pnl_results = run_pnl_analysis(split, schemes, return_type="contemp",
                                        threshold=0.0, eval_segment="test")

    if verbose and not df.empty:
        print(f"\n  {'Scheme':<25} {'Gross SR':>10} {'Net SR':>10} "
              f"{'Hit Rate':>10} {'BE Spread':>12} {'Trades':>8}")
        print(f"  {'-' * 78}")
        for _, r in df.sort_values("gross_sharpe", ascending=False).iterrows():
            print(f"  {r['scheme']:<25} {r['gross_sharpe']:>10.2f} "
                  f"{r['net_sharpe']:>10.2f} {r['hit_rate']:>10.4f} "
                  f"${r['breakeven_spread']:>11.6f} {r['n_trades']:>8}")

    return df, pnl_results


def _run_agentic(
    split: DataSplit,
    dry_run: bool,
    model: str,
    verbose: bool,
) -> dict:
    from .agents.orchestrator import run_orchestrator

    result = run_orchestrator(
        split, max_rounds=5, dry_run=dry_run,
        model=model, verbose=verbose,
    )

    if verbose:
        rankings = result["final_rankings"]
        if not rankings.empty:
            print(f"\n  Converged: {result['converged']}")
            print(f"  Top scheme: {rankings.iloc[0]['scheme']}  "
                  f"R²={rankings.iloc[0]['oos_r2_combined']:.4f}")
            if result.get("test_result"):
                tr = result["test_result"]
                print(f"  Test R²: {tr.oos_r2_combined:.4f}")

    return result


def _run_ablation(split: DataSplit, n_budget: int, verbose: bool) -> pd.DataFrame:
    from .agents.ablation import run_ablation

    df = run_ablation(split, n_budget=n_budget, return_type="contemp")

    if verbose and not df.empty:
        print(f"\n  {'Method':<20} {'Best Scheme':<35} {'R²':>8} "
              f"{'# Eval':>8} {'Time':>8}")
        print(f"  {'-' * 82}")
        for _, r in df.iterrows():
            print(f"  {r['method']:<20} {r['best_scheme']:<35} "
                  f"{r['best_oos_r2']:>8.4f} {r['n_evaluated']:>8} "
                  f"{r['wall_time_sec']:>7.1f}s")

    return df


def _run_best_combo(
    split: DataSplit,
    schemes: list[WeightingScheme],
    bucket_size: str,
    verbose: bool,
) -> pd.DataFrame:
    """Run best-combination search: try all (scheme_trade, scheme_cancel, scheme_submit)."""
    df = run_horse_race_best_combo(split, schemes, return_type="contemp")

    if verbose and not df.empty:
        top5 = df.head(5)
        print(f"\n  Top 5 combinations:")
        print(f"  {'Trade Scheme':<22} {'Cancel Scheme':<22} "
              f"{'Submit Scheme':<22} {'Combined R²':>12}")
        print(f"  {'-' * 80}")
        for _, r in top5.iterrows():
            print(f"  {r['scheme_trade']:<22} {r['scheme_cancel']:<22} "
                  f"{r['scheme_submit']:<22} {r['oos_r2_combined']:>12.4f}")

        best = df.iloc[0]
        same_scheme = (best["scheme_trade"] == best["scheme_cancel"]
                       == best["scheme_submit"])
        print(f"\n  Best combo uses {'same' if same_scheme else 'different'} "
              f"scheme(s) per signal type")

    return df


def _run_standardisation_robustness(
    decomposed: list,
    bucket_size: str,
    schemes: list[WeightingScheme],
    verbose: bool,
) -> pd.DataFrame:
    """Run pipeline with 3 standardisation variants: 5d, 20d, raw."""
    bucketed = bucket_all_days(decomposed, bucket_size)
    is_daily = BUCKET_MINUTES[bucket_size] is None
    contemp, fwd = compute_intraday_returns(bucketed)
    markout = compute_markout_returns(bucketed) if is_daily else None

    train_end = _compute_train_end_date(bucketed)

    all_rows = []
    variants = [
        (5, "zscore_5d", False),
        (ZSCORE_WINDOW_ROBUST, "zscore_20d", False),
        (0, "raw", True),
    ]

    for window, label, raw in variants:
        if verbose:
            print(f"\n  Variant: {label}")

        features = rolling_zscore(
            bucketed, contemp, fwd, window_days=window,
            markout=markout, raw=raw, train_end_date=train_end,
        )
        split = temporal_split(features, split_ratios=(0.6, 0.2, 0.2))
        hr_df = run_horse_race(split, schemes, bucket_size,
                               return_types=["contemp"])

        hr_df["standardisation"] = label
        all_rows.append(hr_df)

    result = pd.concat(all_rows, ignore_index=True)

    if verbose:
        pivot = result[result["return_type"] == "contemp"].pivot_table(
            index="scheme", columns="standardisation",
            values="oos_r2_combined", aggfunc="first",
        )
        if not pivot.empty:
            print(f"\n  R² comparison across standardisation variants:")
            print(pivot.to_string())

    return result


def _run_weight_stability(
    decomposed: list,
    bucket_size: str,
    verbose: bool,
) -> pd.DataFrame:
    """Run weight stability analysis for PLS and ElasticNet schemes."""
    from .eval.weight_stability import compute_weight_stability, summarize_stability
    from .schemes.tier_d import PLSWeighting
    from .schemes.tier_k import ElasticNetWeighting
    from .schemes.tier0 import EqualWeight

    bucketed = bucket_all_days(decomposed, bucket_size)
    is_daily = BUCKET_MINUTES[bucket_size] is None
    contemp, fwd = compute_intraday_returns(bucketed)
    markout = compute_markout_returns(bucketed) if is_daily else None
    train_end = _compute_train_end_date(bucketed)
    features = rolling_zscore(
        bucketed, contemp, fwd, markout=markout, train_end_date=train_end)

    test_schemes = [
        EqualWeight(),
        PLSWeighting(),
        ElasticNetWeighting(),
    ]

    rows = []
    for scheme in test_schemes:
        try:
            stab_df = compute_weight_stability(features, scheme)
            summary = summarize_stability(stab_df)
            summary["scheme"] = scheme.name
            rows.append(summary)
            if verbose:
                print(f"  {scheme.name:<25} cosine_sim={summary['mean_cosine_sim']:.4f} "
                      f"(±{summary['std_cosine_sim']:.4f}), "
                      f"L2={summary['mean_l2']:.4f}, windows={summary['n_windows']}")
        except Exception as e:
            if verbose:
                print(f"  {scheme.name:<25} FAILED: {e}")

    return pd.DataFrame(rows)


def _run_multi_stock(
    universe_csv: str,
    bucket_size: str,
    output_dir: str,
    schemes: list[WeightingScheme],
    n_jobs: int,
    verbose: bool,
) -> dict:
    """Run multi-stock pipeline: per-stock horse races, cross-impact, estimation specs."""
    universe = load_universe(universe_csv)
    sector_map = build_sector_map(universe)
    liquidity_groups = build_liquidity_groups(universe)

    if verbose:
        print(f"  Universe: {len(universe)} stocks")
        for s in universe:
            print(f"    {s.ticker}: {s.gics_sector}, spread={s.avg_spread:.4f}, "
                  f"liq_q={s.liquidity_quartile}")

    # Build features per stock and apply shared temporal split
    stock_features = {}
    stock_decomposed = {}
    for stock in universe:
        try:
            from .multi.runner import _is_7z_layout

            use_7z = _is_7z_layout(stock.data_dir)
            if use_7z:
                trading_days_7z = discover_trading_days_7z(
                    stock.data_dir, ticker=stock.ticker
                )
                if not trading_days_7z:
                    continue
            else:
                trading_days = discover_trading_days(
                    stock.data_dir, ticker=stock.ticker
                )
                if not trading_days:
                    continue
            raws = []
            if use_7z:
                for date_str, archive_path in trading_days_7z:
                    try:
                        raws.append(load_lobster_or_reconstructed_day_7z(
                            archive_path, stock.ticker, date_str
                        ))
                    except Exception:
                        continue
            else:
                for _, msg_path, book_path in trading_days:
                    try:
                        raws.append(load_lobster_day(msg_path, book_path))
                    except Exception:
                        continue
            if not raws:
                continue
            decomp = [decompose_day(r) for r in raws]
            stock_decomposed[stock.ticker] = decomp
            bucketed = bucket_all_days(decomp, bucket_size)
            is_daily = BUCKET_MINUTES[bucket_size] is None
            contemp, fwd = compute_intraday_returns(bucketed)
            markout = compute_markout_returns(bucketed) if is_daily else None
            features = rolling_zscore(bucketed, contemp, fwd, markout=markout)
            stock_features[stock.ticker] = features
            if verbose:
                print(f"  {stock.ticker}: {len(set(features.dates))} trading days, "
                      f"{len(features.dates)} total buckets")
        except Exception as e:
            if verbose:
                print(f"  {stock.ticker}: FAILED — {e}")

    if len(stock_features) < 2:
        if verbose:
            print("  Need >=2 stocks for multi-stock analysis, skipping")
        return {"tables": {}, "cross_impact": pd.DataFrame(),
                "cross_impact_forward": pd.DataFrame(),
                "estimation_specs": {}}

    # Shared temporal split boundaries
    all_dates = sorted(set(d for f in stock_features.values() for d in f.dates))
    n = len(all_dates)
    train_end = all_dates[int(n * 0.6) - 1]
    val_end = all_dates[int(n * 0.8) - 1]

    if verbose:
        print(f"  Shared split: train_end={train_end}, val_end={val_end}")

    # Re-build features with train_end_date restriction on z-scoring
    for ticker, decomp in stock_decomposed.items():
        bucketed = bucket_all_days(decomp, bucket_size)
        is_daily = BUCKET_MINUTES[bucket_size] is None
        contemp, fwd = compute_intraday_returns(bucketed)
        markout = compute_markout_returns(bucketed) if is_daily else None
        stock_features[ticker] = rolling_zscore(
            bucketed, contemp, fwd, markout=markout, train_end_date=train_end)

    stock_splits = {}
    for ticker, features in stock_features.items():
        stock_splits[ticker] = temporal_split(
            features, split_dates=(train_end, val_end))

    # Per-stock horse races
    hr_results = {}
    for ticker, split in stock_splits.items():
        try:
            hr_df = run_horse_race(split, schemes, bucket_size)
            hr_results[ticker] = hr_df
            if verbose and not hr_df.empty:
                best = hr_df.sort_values("oos_r2_combined", ascending=False).iloc[0]
                print(f"  {ticker}: best={best['scheme']}, R²={best['oos_r2_combined']:.4f}")
        except Exception as e:
            if verbose:
                print(f"  {ticker} horse race failed: {e}")

    # Cross-impact analysis
    cross_df = pd.DataFrame()
    try:
        # Pick best scheme across stocks
        best_scheme = schemes[0]
        if hr_results:
            avg_r2 = {}
            for scheme in schemes:
                r2s = []
                for ticker, df in hr_results.items():
                    row = df[(df["scheme"] == scheme.name) & (df["return_type"] == "contemp")]
                    if not row.empty:
                        r2s.append(row.iloc[0]["oos_r2_combined"])
                if r2s:
                    avg_r2[scheme.name] = np.mean(r2s)
            if avg_r2:
                best_name = max(avg_r2, key=avg_r2.get)
                best_scheme = next(s for s in schemes if s.name == best_name)

        cross_df = run_cross_impact_analysis(
            stock_splits, best_scheme, sector_map, return_type="contemp")

        if verbose:
            if cross_df.empty:
                print("  Cross-impact: no results (need >=2 stocks in same sector)")
            else:
                print(f"\n  Cross-impact results:")
                print(cross_df.to_string(index=False))
    except Exception as e:
        if verbose:
            print(f"  Cross-impact failed: {e}")

    # Forward cross-impact: daily OFI → next-day markout (proposal §3.7 setting 2)
    cross_df_fwd = pd.DataFrame()
    try:
        daily_stock_splits = {}
        for ticker, decomp in stock_decomposed.items():
            bucketed_daily = bucket_all_days(decomp, "1d")
            contemp_d, fwd_d = compute_intraday_returns(bucketed_daily)
            markout_d = compute_markout_returns(bucketed_daily)
            features_d = rolling_zscore(
                bucketed_daily, contemp_d, fwd_d,
                markout=markout_d, train_end_date=train_end)
            daily_stock_splits[ticker] = temporal_split(
                features_d, split_dates=(train_end, val_end))

        if daily_stock_splits:
            cross_df_fwd = run_cross_impact_analysis(
                daily_stock_splits, best_scheme, sector_map, return_type="clcl")
            if verbose:
                if cross_df_fwd.empty:
                    print("  Forward cross-impact: no results "
                          "(need >=2 stocks in same sector)")
                else:
                    print(f"\n  Forward cross-impact (CLCL):")
                    print(cross_df_fwd.to_string(index=False))
    except Exception as e:
        if verbose:
            print(f"  Forward cross-impact failed: {e}")

    # Estimation specifications for top schemes
    estimation_results = {}
    top_scheme_names = []
    if hr_results:
        combined_avg = {}
        for scheme in schemes:
            r2s = []
            for ticker, df in hr_results.items():
                row = df[(df["scheme"] == scheme.name) & (df["return_type"] == "contemp")]
                if not row.empty:
                    r2s.append(row.iloc[0]["oos_r2_combined"])
            if r2s:
                combined_avg[scheme.name] = np.mean(r2s)
        top_scheme_names = sorted(combined_avg, key=combined_avg.get, reverse=True)[:3]

    for sname in top_scheme_names:
        scheme_obj = next((s for s in schemes if s.name == sname), None)
        if scheme_obj is None:
            continue
        try:
            spec_df = compare_estimation_specs(stock_splits, scheme_obj, liquidity_groups)
            estimation_results[sname] = spec_df
            if verbose and not spec_df.empty:
                print(f"\n  Estimation specs for {sname}:")
                print(spec_df.to_string(index=False))
        except Exception as e:
            if verbose:
                print(f"  Estimation specs for {sname} failed: {e}")

    # Save results
    tables = {}
    if output_dir:
        from .multi.aggregate import generate_results_tables
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ticker, df in hr_results.items():
            df.to_json(out / f"{ticker}_results.json", orient="records", indent=2)
        if not cross_df.empty:
            cross_df.to_csv(out / "cross_impact.csv", index=False)
        for sname, spec_df in estimation_results.items():
            spec_df.to_csv(out / f"estimation_specs_{sname}.csv", index=False)
        tables = generate_results_tables(str(out), universe)

    return {
        "tables": tables,
        "cross_impact": cross_df,
        "cross_impact_forward": cross_df_fwd,
        "estimation_specs": estimation_results,
    }


def _build_unified_results_table(results: dict) -> pd.DataFrame:
    """Consolidate all results into scheme x bucket x return_type x stratum."""
    rows = []
    for bs, hr_df in results.get("horse_race", {}).items():
        if hr_df is None or hr_df.empty:
            continue
        for _, r in hr_df.iterrows():
            row = {
                "bucket_size": bs,
                "segment": "val",
                "scheme": r["scheme"],
                "return_type": r["return_type"],
                "oos_r2_combined": r["oos_r2_combined"],
                "oos_r2_trade": r.get("oos_r2_trade", np.nan),
                "oos_r2_cancel": r.get("oos_r2_cancel", np.nan),
                "oos_r2_submit": r.get("oos_r2_submit", np.nan),
            }

            strata = results.get("stratification", {}).get(bs, {})
            for col, strat_df in strata.items():
                if strat_df is None or strat_df.empty:
                    continue
                match = strat_df[strat_df["scheme"] == r["scheme"]]
                if match.empty:
                    continue
                for c in strat_df.columns:
                    if c.startswith(f"oos_r2_{col}_"):
                        row[c] = match.iloc[0][c]

            rows.append(row)

    for bs, hr_df in results.get("test_horse_race", {}).items():
        if hr_df is None or hr_df.empty:
            continue
        for _, r in hr_df.iterrows():
            rows.append({
                "bucket_size": bs,
                "segment": "test",
                "scheme": r["scheme"],
                "return_type": r["return_type"],
                "oos_r2_combined": r["oos_r2_combined"],
                "oos_r2_trade": r.get("oos_r2_trade", np.nan),
                "oos_r2_cancel": r.get("oos_r2_cancel", np.nan),
                "oos_r2_submit": r.get("oos_r2_submit", np.nan),
            })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["bucket_size", "segment", "return_type", "oos_r2_combined"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)


def main(
    data_dir: str = None,
    bucket_sizes: list[str] = None,
    verbose: bool = True,
    skip_agentic: bool = False,
    skip_ablation: bool = False,
    skip_pnl: bool = False,
    dry_run: bool = True,
    ablation_budget: int = 50,
    model: str = "claude-sonnet-4-6",
    output_dir: str = None,
    universe_csv: str = None,
    n_jobs: int = 1,
) -> dict:
    """
    Run the full pipeline.

    Returns a dict with all results keyed by analysis type.
    """
    if data_dir is None:
        data_dir = str(_DEFAULT_DATA_DIR)
    if bucket_sizes is None:
        bucket_sizes = list(BUCKET_SIZES)

    results = {
        "horse_race": {},
        "test_horse_race": {},
        "statistical_tests": {},
        "test_statistical_tests": {},
        "stratification": {},
        "best_combo": {},
        "pnl": {},
        "pnl_objects": {},
        "agentic": None,
        "ablation": None,
        "standardisation_robustness": None,
        "weight_stability": None,
        "multi_stock": None,
        "cross_impact": None,
        "cross_impact_forward": None,
        "estimation_specs": None,
        "unified_table": None,
    }

    # ── 1. Load and decompose (once) ─────────────────────────────────────
    _section("1. LOAD AND DECOMPOSE")
    t0 = time.time()
    decomposed = _load_and_decompose(data_dir, verbose)
    if verbose:
        print(f"  ({time.time() - t0:.1f}s)")

    # ── 2. Per-bucket evaluation ──────────────────────────────────────────
    schemes = get_all_schemes()
    splits = {}

    for bs in bucket_sizes:
        _section(f"2. HORSE RACE — {bs}")
        t0 = time.time()

        split = _build_split(decomposed, bs, verbose)
        splits[bs] = split

        # 2a. Approach A horse race
        hr_df, hr_results = _run_horse_race_for_bucket(
            split, schemes, bs, verbose
        )
        results["horse_race"][bs] = hr_df

        # 2b. Statistical tests (DM + MCS)
        if len(hr_results) >= 2:
            _section(f"3. STATISTICAL TESTS — {bs}")
            dm_df, mcs = _run_statistical_tests(hr_results, bs, verbose)
            results["statistical_tests"][bs] = {"dm": dm_df, "mcs": mcs}

        # 2c. Stratification
        _section(f"4. STRATIFICATION — {bs}")
        strata = _run_stratification(split, schemes, bs, verbose)
        results["stratification"][bs] = strata

        # 2d. Best-combination search (Approach A payoff)
        _section(f"4b. BEST COMBO — {bs}")
        best_combo_df = _run_best_combo(split, schemes, bs, verbose)
        results["best_combo"][bs] = best_combo_df

        # 2e. Locked test-set evaluation + DM/MCS on test
        _section(f"5. TEST-SET EVALUATION — {bs}")
        test_results = []
        for scheme in schemes:
            try:
                r = evaluate_approach_a(
                    split, scheme, return_type="contemp", eval_segment="test")
                test_results.append(r)
            except (ValueError, np.linalg.LinAlgError, NotImplementedError):
                continue

        if test_results:
            test_rows = []
            for r in test_results:
                test_rows.append({
                    "scheme": r.scheme_name,
                    "return_type": "contemp",
                    "oos_r2_trade": r.oos_r2_per_type.get("trade", np.nan),
                    "oos_r2_cancel": r.oos_r2_per_type.get("cancel", np.nan),
                    "oos_r2_submit": r.oos_r2_per_type.get("submit", np.nan),
                    "oos_r2_combined": r.oos_r2_combined,
                })
            test_hr_df = pd.DataFrame(test_rows).sort_values(
                "oos_r2_combined", ascending=False)
            results["test_horse_race"][bs] = test_hr_df

            if verbose:
                print(f"\n  Test-set results (contemp):")
                print(f"  {'Scheme':<25} {'Combined R²':>12}")
                print(f"  {'-' * 40}")
                for _, r in test_hr_df.iterrows():
                    print(f"  {r['scheme']:<25} {r['oos_r2_combined']:>12.4f}")

            # DM/MCS on test set
            if len(test_results) >= 2:
                test_dm_df, test_mcs = _run_statistical_tests(
                    test_results, bs, verbose)
                results["test_statistical_tests"][bs] = {
                    "dm": test_dm_df, "mcs": test_mcs}

        if verbose:
            print(f"\n  Total time for {bs}: {time.time() - t0:.1f}s")

    # ── 3. PnL analysis (on 1min, test set) ──────────────────────────────
    if not skip_pnl and "1min" in splits:
        _section("6. PNL ANALYSIS (1min, test set)")
        t0 = time.time()
        pnl_df, pnl_objs = _run_pnl(splits["1min"], schemes, verbose)
        results["pnl"]["1min"] = pnl_df
        results["pnl_objects"]["1min"] = pnl_objs
        if verbose:
            print(f"\n  ({time.time() - t0:.1f}s)")

    # ── 4. Agentic orchestrator (on 1min validation) ─────────────────────
    if not skip_agentic and "1min" in splits:
        mode = "DRY-RUN" if dry_run else "LIVE"
        _section(f"7. AGENTIC ORCHESTRATOR ({mode})")
        t0 = time.time()
        agentic = _run_agentic(splits["1min"], dry_run, model, verbose)
        results["agentic"] = agentic
        if verbose:
            print(f"\n  ({time.time() - t0:.1f}s)")

    # ── 5. Ablation baselines ────────────────────────────────────────────
    if not skip_ablation and "1min" in splits:
        _section(f"8. ABLATION BASELINES (budget={ablation_budget})")
        t0 = time.time()
        ablation_df = _run_ablation(splits["1min"], ablation_budget, verbose)
        results["ablation"] = ablation_df

        # Head-to-head comparison
        if verbose and results["agentic"] is not None:
            agentic_rankings = results["agentic"]["final_rankings"]
            if not agentic_rankings.empty and not ablation_df.empty:
                ar2 = float(agentic_rankings.iloc[0]["oos_r2_combined"])
                n_agentic = sum(
                    len(rr.results) for rr in results["agentic"]["rounds"]
                )
                print(f"\n  Agentic vs Ablation:")
                print(f"    Agentic:  R²={ar2:.4f} ({n_agentic} evaluations)")
                for _, row in ablation_df.iterrows():
                    print(f"    {row['method']:<12} R²={row['best_oos_r2']:.4f} "
                          f"({row['n_evaluated']} evaluations)")
        if verbose:
            print(f"\n  ({time.time() - t0:.1f}s)")

    # ── 6. Standardisation robustness (on 1min) ────────────────────────
    if "1min" in splits:
        _section("9. STANDARDISATION ROBUSTNESS (1min)")
        t0 = time.time()
        rob_df = _run_standardisation_robustness(decomposed, "1min", schemes, verbose)
        results["standardisation_robustness"] = rob_df
        if verbose:
            print(f"\n  ({time.time() - t0:.1f}s)")

    # ── 7. Weight stability (on 1min) ───────────────────────────────────
    if "1min" in splits:
        _section("10. WEIGHT STABILITY (1min)")
        t0 = time.time()
        stability_df = _run_weight_stability(decomposed, "1min", verbose)
        results["weight_stability"] = stability_df
        if verbose:
            print(f"\n  ({time.time() - t0:.1f}s)")

    # ── 8. Multi-stock analysis ─────────────────────────────────────────
    if universe_csv is not None:
        _section("11. MULTI-STOCK ANALYSIS")
        t0 = time.time()
        multi_results = _run_multi_stock(
            universe_csv, "1min", output_dir, schemes, n_jobs, verbose
        )
        results["multi_stock"] = multi_results["tables"]
        results["cross_impact"] = multi_results["cross_impact"]
        results["cross_impact_forward"] = multi_results["cross_impact_forward"]
        results["estimation_specs"] = multi_results["estimation_specs"]
        if verbose:
            print(f"\n  ({time.time() - t0:.1f}s)")

    # ── 9. Cross-bucket summary ──────────────────────────────────────────
    _section("12. CROSS-BUCKET SUMMARY")
    if verbose:
        print(f"\n  {'Bucket':<8} {'Best Scheme':<25} {'Combined R²':>12} "
              f"{'Trade':>8} {'Cancel':>8} {'Submit':>8} {'MCS':>20}")
        print(f"  {'-' * 95}")

        for bs in bucket_sizes:
            hr = results["horse_race"].get(bs)
            if hr is None or hr.empty:
                continue
            contemp = hr[hr["return_type"] == "contemp"]
            if contemp.empty:
                continue
            best = contemp.sort_values(
                "oos_r2_combined", ascending=False
            ).iloc[0]

            mcs_str = ""
            st = results["statistical_tests"].get(bs)
            if st:
                mcs_str = ", ".join(st["mcs"]["mcs_members"][:2])
                if len(st["mcs"]["mcs_members"]) > 2:
                    mcs_str += "..."

            print(f"  {bs:<8} {best['scheme']:<25} "
                  f"{best['oos_r2_combined']:>12.4f} "
                  f"{best['oos_r2_trade']:>8.4f} "
                  f"{best['oos_r2_cancel']:>8.4f} "
                  f"{best['oos_r2_submit']:>8.4f} "
                  f"{mcs_str:>20}")

    # ── Unified results table ──────────────────────────────────────────
    unified = _build_unified_results_table(results)
    results["unified_table"] = unified

    # ── Save results ─────────────────────────────────────────────────────
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        for bs, hr_df in results["horse_race"].items():
            hr_df.to_csv(out / f"horse_race_{bs}.csv", index=False)

        for bs, strata in results["stratification"].items():
            for col, df in strata.items():
                if not df.empty:
                    df.to_csv(
                        out / f"stratification_{bs}_{col}.csv", index=False
                    )

        for bs, pnl_df in results["pnl"].items():
            if not pnl_df.empty:
                pnl_df.to_csv(out / f"pnl_{bs}.csv", index=False)

        if results["ablation"] is not None and not results["ablation"].empty:
            results["ablation"].to_csv(out / "ablation.csv", index=False)

        if results["agentic"] is not None:
            ag = results["agentic"]
            ag_rows = []
            for rr in ag["rounds"]:
                for r in rr.results:
                    ag_rows.append({
                        "round": rr.round_num,
                        "scheme": r.scheme_name,
                        "oos_r2_trade": r.oos_r2_per_type.get("trade", np.nan),
                        "oos_r2_cancel": r.oos_r2_per_type.get("cancel", np.nan),
                        "oos_r2_submit": r.oos_r2_per_type.get("submit", np.nan),
                        "oos_r2_combined": r.oos_r2_combined,
                    })
            if ag_rows:
                pd.DataFrame(ag_rows).to_csv(
                    out / "agentic_rounds.csv", index=False)
            rankings = ag["final_rankings"]
            if rankings is not None and not rankings.empty:
                rankings.to_csv(out / "agentic_rankings.csv", index=False)
            if ag["test_result"] is not None:
                tr = ag["test_result"]
                pd.DataFrame([{
                    "scheme": tr.scheme_name,
                    "oos_r2_trade": tr.oos_r2_per_type.get("trade", np.nan),
                    "oos_r2_cancel": tr.oos_r2_per_type.get("cancel", np.nan),
                    "oos_r2_submit": tr.oos_r2_per_type.get("submit", np.nan),
                    "oos_r2_combined": tr.oos_r2_combined,
                    "converged": ag["converged"],
                    "n_rounds": len(ag["rounds"]),
                }]).to_csv(out / "agentic_test.csv", index=False)

        for bs, combo_df in results["best_combo"].items():
            if combo_df is not None and not combo_df.empty:
                combo_df.to_csv(out / f"best_combo_{bs}.csv", index=False)

        if results["standardisation_robustness"] is not None:
            results["standardisation_robustness"].to_csv(
                out / "standardisation_robustness.csv", index=False)

        if results["weight_stability"] is not None and not results["weight_stability"].empty:
            results["weight_stability"].to_csv(
                out / "weight_stability.csv", index=False)

        for bs, df in results["test_horse_race"].items():
            if df is not None and not df.empty:
                df.to_csv(out / f"test_horse_race_{bs}.csv", index=False)

        if results["unified_table"] is not None and not results["unified_table"].empty:
            results["unified_table"].to_csv(
                out / "unified_results.csv", index=False)

        # Generate figures
        from .viz import generate_all_figures
        generate_all_figures(results, str(out))

        if verbose:
            print(f"\n  Results saved to {out}/")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OFI Weighting Schemes — Full Pipeline"
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument(
        "--bucket-sizes", type=str, nargs="+",
        default=None,
        help="Bucket sizes to evaluate (default: all 6)",
    )
    parser.add_argument("--skip-agentic", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-pnl", action="store_true")
    parser.add_argument("--live", action="store_true",
                        help="Use live LLM for agentic (default: dry-run)")
    parser.add_argument("--ablation-budget", type=int, default=50)
    parser.add_argument("--model", type=str, default="claude-sonnet-4-6")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--universe", type=str, default=None,
                        help="Path to universe.csv for multi-stock mode")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Parallel workers for multi-stock")
    parser.add_argument("--quiet", action="store_true")

    args = parser.parse_args()
    main(
        data_dir=args.data_dir,
        bucket_sizes=args.bucket_sizes,
        verbose=not args.quiet,
        skip_agentic=args.skip_agentic,
        skip_ablation=args.skip_ablation,
        skip_pnl=args.skip_pnl,
        dry_run=not args.live,
        ablation_budget=args.ablation_budget,
        model=args.model,
        output_dir=args.output_dir,
        universe_csv=args.universe,
        n_jobs=args.n_jobs,
    )
