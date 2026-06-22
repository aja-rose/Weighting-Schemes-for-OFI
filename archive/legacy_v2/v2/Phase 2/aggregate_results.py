#!/usr/bin/env python3
"""
Aggregate per-stock evaluation results into pooled summaries.

After a Hoffman2 job array completes (one run_evaluation.py per stock),
this script reads all per-stock JSONs and produces:
  - Pooled OOS R² (averaged across stocks)
  - Per-liquidity-quartile rankings
  - Per-stock result table
  - Combined JSON for Phase 3 orchestrator consumption

Usage:
    python3 aggregate_results.py --results-dir results/
    python3 aggregate_results.py --results-dir results/ --universe stock_universe.csv
"""

import argparse
import json
import numpy as np
from pathlib import Path


def load_stock_results(results_dir: str) -> list:
    """Load all evaluation_results.json files from subdirectories."""
    results = []
    rdir = Path(results_dir)
    for json_path in sorted(rdir.rglob("evaluation_results.json")):
        with open(json_path) as f:
            data = json.load(f)
        data['_path'] = str(json_path)
        results.append(data)
    return results


def load_universe(universe_path: str) -> dict:
    """
    Load stock_universe.csv with columns: ticker, liquidity_quartile, ...
    Returns {ticker: {quartile: int, ...}}.
    """
    import csv
    universe = {}
    with open(universe_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            ticker = row['ticker']
            universe[ticker] = {
                'liquidity_quartile': int(row.get('liquidity_quartile', 0)),
            }
    return universe


def aggregate(stock_results: list, universe: dict = None) -> dict:
    """
    Compute pooled and per-quartile OOS R² from per-stock results.

    Returns dict with:
      pooled_r2:    {scheme: {h: mean_r2}}
      per_stock:    [{ticker, scheme, h, r2}, ...]
      per_quartile: {quartile: {scheme: {h: mean_r2}}}  (if universe provided)
    """
    schemes = set()
    horizons = set()
    per_stock = []

    for result in stock_results:
        ticker = result.get('ticker', 'UNKNOWN')
        oos = result.get('oos_r2', {})
        for scheme, h_vals in oos.items():
            schemes.add(scheme)
            for h_str, r2 in h_vals.items():
                h = int(h_str)
                horizons.add(h)
                if r2 is not None:
                    per_stock.append({
                        'ticker': ticker,
                        'scheme': scheme,
                        'horizon': h,
                        'oos_r2': r2,
                    })

    schemes = sorted(schemes)
    horizons = sorted(horizons)

    # Pooled averages
    pooled = {s: {h: [] for h in horizons} for s in schemes}
    for row in per_stock:
        pooled[row['scheme']][row['horizon']].append(row['oos_r2'])

    pooled_r2 = {}
    for s in schemes:
        pooled_r2[s] = {}
        for h in horizons:
            vals = pooled[s][h]
            pooled_r2[s][str(h)] = float(np.mean(vals)) if vals else None

    output = {
        'n_stocks': len(stock_results),
        'schemes': schemes,
        'horizons': horizons,
        'pooled_r2': pooled_r2,
        'per_stock': per_stock,
    }

    # Per-quartile (if universe provided)
    if universe:
        quartiles = sorted(set(v['liquidity_quartile'] for v in universe.values()))
        per_q = {q: {s: {h: [] for h in horizons} for s in schemes} for q in quartiles}

        for row in per_stock:
            ticker = row['ticker']
            if ticker in universe:
                q = universe[ticker]['liquidity_quartile']
                per_q[q][row['scheme']][row['horizon']].append(row['oos_r2'])

        per_quartile = {}
        for q in quartiles:
            per_quartile[str(q)] = {}
            for s in schemes:
                per_quartile[str(q)][s] = {}
                for h in horizons:
                    vals = per_q[q][s][h]
                    per_quartile[str(q)][s][str(h)] = (
                        float(np.mean(vals)) if vals else None
                    )

        output['per_quartile'] = per_quartile

    # Rankings
    output['rankings'] = {}
    for h in horizons:
        ranked = sorted(
            [(s, pooled_r2[s][str(h)]) for s in schemes
             if pooled_r2[s][str(h)] is not None],
            key=lambda x: x[1],
            reverse=True,
        )
        output['rankings'][str(h)] = [
            {'scheme': s, 'oos_r2': round(r2, 8)} for s, r2 in ranked
        ]

    return output


def print_pooled_table(agg: dict) -> None:
    schemes = agg['schemes']
    horizons = agg['horizons']
    pooled = agg['pooled_r2']

    print(f"\nPooled OOS R-squared (mean across {agg['n_stocks']} stocks)")
    header = f"{'Scheme':<25}" + "".join(f"{'h=' + str(h) + ' min':>14}" for h in horizons)
    print(header)
    print("-" * len(header))
    for s in schemes:
        row = f"{s:<25}"
        for h in horizons:
            val = pooled[s][str(h)]
            row += f"{val:>14.6f}" if val is not None else f"{'N/A':>14}"
        print(row)

    print(f"\nRankings:")
    for h in horizons:
        entries = ", ".join(
            f"{r['scheme']} ({r['oos_r2']:.6f})"
            for r in agg['rankings'][str(h)]
        )
        print(f"  h={h}: {entries}")


def main():
    parser = argparse.ArgumentParser(description="Aggregate per-stock results")
    parser.add_argument("--results-dir", required=True, help="Directory with per-stock results")
    parser.add_argument("--universe", default=None, help="stock_universe.csv for quartile analysis")
    parser.add_argument("--output", default="aggregated_results.json")
    args = parser.parse_args()

    stock_results = load_stock_results(args.results_dir)
    if not stock_results:
        print(f"No evaluation_results.json found in {args.results_dir}")
        return

    print(f"Found {len(stock_results)} stock result files")
    tickers = [r.get('ticker', '?') for r in stock_results]
    print(f"Tickers: {', '.join(tickers)}")

    universe = load_universe(args.universe) if args.universe else None
    agg = aggregate(stock_results, universe)
    print_pooled_table(agg)

    if universe and 'per_quartile' in agg:
        print(f"\nPer-Liquidity-Quartile Rankings (h=1):")
        for q, q_data in sorted(agg['per_quartile'].items()):
            ranked = sorted(
                [(s, v.get('1')) for s, v in q_data.items() if v.get('1') is not None],
                key=lambda x: x[1], reverse=True,
            )
            top = ranked[0] if ranked else ('N/A', 0)
            print(f"  Q{q}: best = {top[0]} ({top[1]:.6f})")

    with open(args.output, 'w') as f:
        json.dump(agg, f, indent=2, default=str)
    print(f"\nAggregated results saved to {args.output}")


if __name__ == "__main__":
    main()
