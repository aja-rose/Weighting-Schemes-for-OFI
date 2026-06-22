#!/usr/bin/env python3
"""
Phase 2: Run expanding-window evaluation on available LOBSTER data.

Usage:
    # Local prototype (PSA 2016 sample)
    python3 run_evaluation.py
    python3 run_evaluation.py --max-days 50
    python3 run_evaluation.py --schemes equal_weight inverse_level

    # Hoffman2 multi-stock (called once per stock by job array)
    python3 run_evaluation.py --data-dir /path/to/AAPL_data --output-dir results/AAPL
    python3 run_evaluation.py --data-dir /path/to/MSFT_data --output-dir results/MSFT
"""

import sys
import os
import json
import re
import time
import argparse
import pickle
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from time_aggregation import load_all_days
from evaluation import expanding_window_evaluate, print_results_table, ALL_SCHEMES


DEFAULT_DATA_DIR = str(
    Path(__file__).resolve().parent.parent
    / "LOBSTER_Sample"
    / "_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10"
)


def extract_ticker(data_dir: str) -> str:
    """Extract stock ticker from LOBSTER directory name (e.g., 'PSA' from '...__PSA_2016...')."""
    dirname = Path(data_dir).name
    m = re.search(r'__([A-Z]+)_\d{4}', dirname)
    if m:
        return m.group(1)
    parts = dirname.split('_')
    for p in parts:
        if p.isalpha() and p.isupper() and 1 <= len(p) <= 5:
            return p
    return "UNKNOWN"


def main():
    parser = argparse.ArgumentParser(description="Phase 2 OOS evaluation")
    parser.add_argument(
        "--data-dir", default=DEFAULT_DATA_DIR,
        help="LOBSTER data directory",
    )
    parser.add_argument(
        "--max-days", type=int, default=None,
        help="Limit number of trading days (for quick testing)",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Don't use or create cached binned data",
    )
    parser.add_argument(
        "--schemes", nargs="+", default=None,
        help="Evaluate only specified schemes",
    )
    parser.add_argument(
        "--min-train-days", type=int, default=20,
        help="Minimum training days before first OOS prediction",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory for output files (default: Phase 2 directory). "
             "Created if it doesn't exist. Use for multi-stock Hoffman2 runs.",
    )
    args = parser.parse_args()

    # --- Resolve output paths -------------------------------------------
    ticker = extract_ticker(args.data_dir)
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(__file__).resolve().parent

    output_json = str(out_dir / "evaluation_results.json")
    output_pkl = str(out_dir / "evaluation_detail.pkl")
    cache_path = str(out_dir / f"{ticker.lower()}_binned.pkl")

    print("=" * 70)
    print(f"Phase 2: Expanding-Window Out-of-Sample Evaluation — {ticker}")
    print("=" * 70)

    # --- Load and aggregate data ----------------------------------------
    print(f"\nData source: {args.data_dir}")
    print(f"Ticker: {ticker}")
    print(f"Output: {out_dir}")
    cache = None if args.no_cache else cache_path

    t0 = time.time()
    daily_data = load_all_days(args.data_dir, cache_path=cache)
    print(f"Data loaded in {time.time() - t0:.1f}s")

    if args.max_days:
        dates = sorted(daily_data.keys())[:args.max_days]
        daily_data = {d: daily_data[d] for d in dates}
        print(f"Limited to {len(daily_data)} days")

    # --- Run evaluation -------------------------------------------------
    schemes = args.schemes or ALL_SCHEMES
    print(f"\nSchemes: {', '.join(schemes)}")
    print(f"Horizons: 1, 5, 10 minutes")
    print(f"Min training days: {args.min_train_days}")
    print(f"Total days available: {len(daily_data)}")
    print(f"OOS test days: {len(daily_data) - args.min_train_days}")
    print()

    t0 = time.time()
    results = expanding_window_evaluate(
        daily_data,
        schemes=schemes,
        min_train_days=args.min_train_days,
    )
    eval_time = time.time() - t0

    # --- Print results --------------------------------------------------
    n_preds = sum(
        len(results['predictions'][s][h])
        for s in schemes for h in [1, 5, 10]
    )
    print(f"\nEvaluation completed in {eval_time:.1f}s")
    print(f"\n{'=' * 70}")
    print("Out-of-Sample R-squared (Campbell-Thompson 2008)")
    print(f"Test days: {results['n_test_days']}")
    print(f"Total predictions: {n_preds:,}")
    print(f"{'=' * 70}\n")
    print_results_table(results)

    # --- Sanity checks --------------------------------------------------
    print(f"\n{'=' * 70}")
    print("Sanity Checks")
    print(f"{'=' * 70}")

    oos = results['oos_r2']

    # Check 1: h=1 should generally have highest R-squared
    for scheme in schemes:
        r2_vals = {h: oos[scheme][h] for h in [1, 5, 10]
                   if not np.isnan(oos[scheme][h])}
        if r2_vals:
            best_h = max(r2_vals, key=r2_vals.get)
            if best_h == 1:
                print(f"  [OK] {scheme}: h=1 has highest R2")
            else:
                print(f"  [??] {scheme}: h={best_h} has highest R2 "
                      f"(expected h=1)")

    # Check 2: Elastic Net should give Level 1 nonzero weight
    if 'elastic_net_learned' in results['weights']:
        last_date = sorted(results['weights']['elastic_net_learned'].keys())[-1]
        w = results['weights']['elastic_net_learned'][last_date]
        if w[0] > 0.01:
            print(f"  [OK] elastic_net: Level 1 weight = {w[0]:.3f}")
        else:
            print(f"  [!!] elastic_net: Level 1 weight = {w[0]:.3f} "
                  f"(suspiciously low)")

    # --- Save results ---------------------------------------------------
    output = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'ticker': ticker,
        'data_source': Path(args.data_dir).name,
        'n_levels': 10,
        'min_train_days': args.min_train_days,
        'n_test_days': results['n_test_days'],
        'eval_time_sec': round(eval_time, 1),
        'oos_r2': {
            scheme: {
                str(h): (float(v) if np.isfinite(v) else None)
                for h, v in horizons.items()
            }
            for scheme, horizons in oos.items()
        },
        'rankings': {},
    }
    for h in [1, 5, 10]:
        ranked = sorted(
            [(s, oos[s][h]) for s in schemes if np.isfinite(oos[s][h])],
            key=lambda x: x[1],
            reverse=True,
        )
        output['rankings'][str(h)] = [
            {'scheme': s, 'oos_r2': round(float(r2), 8)} for s, r2 in ranked
        ]

    with open(output_json, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults (JSON) saved to {output_json}")

    # Save detailed results (predictions, weights) as pickle
    detail = {
        'ticker': ticker,
        'predictions': results['predictions'],
        'weights': {
            s: {d: w.tolist() for d, w in dates_w.items()}
            for s, dates_w in results['weights'].items()
        },
        'dates': results['dates'],
    }
    with open(output_pkl, 'wb') as f:
        pickle.dump(detail, f)
    print(f"Details (pickle) saved to {output_pkl}")


if __name__ == "__main__":
    main()
