#!/usr/bin/env python3
"""
Phase 4: Stratified Analysis & Statistical Testing — CLI runner.

Usage:
    # Full run on PSA 2016 with Phase 3 custom schemes
    python3 run_phase4.py

    # Baselines only, fewer MCS bootstrap reps (faster)
    python3 run_phase4.py --no-custom --mcs-bootstrap 200

    # Custom data/output paths
    python3 run_phase4.py --data-cache /path/to/binned.pkl --output-dir results/
"""

import sys
import os
import json
import time
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from stratified_evaluation import (
    build_prediction_frame, add_day_strata, compute_stratified_r2,
)
from statistical_tests import pairwise_dm_tests, model_confidence_set
from pnl_analysis import simulate_pnl


ALL_BASELINE_NAMES = [
    'equal_weight', 'inverse_level', 'exponential_decay',
    'volume_proportional', 'queue_proportional',
    'elastic_net_learned', 'pca_integrated',
]


def load_scheme_specs(phase3_results_path=None):
    specs = [{'name': n, 'type': 'baseline'} for n in ALL_BASELINE_NAMES]

    if phase3_results_path and Path(phase3_results_path).exists():
        with open(phase3_results_path) as f:
            p3 = json.load(f)
        for proposal in p3.get('proposals', []):
            specs.append({
                'name': proposal['name'],
                'type': 'custom',
                'code': proposal['code'],
            })

    return specs


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _scheme_horizon_table(df):
    horizons = sorted(df['horizon'].unique())
    schemes = sorted(df['scheme'].unique(),
                     key=lambda s: -df.loc[
                         (df['scheme'] == s) & (df['horizon'] == horizons[0]),
                         'oos_r2',
                     ].values[0] if len(df.loc[
                         (df['scheme'] == s) & (df['horizon'] == horizons[0]),
                         'oos_r2',
                     ]) else 0)

    header = f"{'Scheme':<30}" + "".join(f"{'h='+str(h):>14}" for h in horizons)
    print(header)
    print("-" * len(header))

    for scheme in schemes:
        row = f"{scheme:<30}"
        for h in horizons:
            match = df[(df['scheme'] == scheme) & (df['horizon'] == h)]
            if len(match) == 0 or np.isnan(match['oos_r2'].values[0]):
                row += f"{'N/A':>14}"
            else:
                row += f"{match['oos_r2'].values[0]:>+14.6f}"
        print(row)


def print_r2_table(r2_df, title):
    print(f"\n{'=' * 78}")
    print(title)
    print(f"{'=' * 78}")

    if 'stratum' in r2_df.columns:
        for stratum in sorted(r2_df['stratum'].unique()):
            sub = r2_df[r2_df['stratum'] == stratum]
            print(f"\n--- {stratum} ---")
            _scheme_horizon_table(sub)
    else:
        _scheme_horizon_table(r2_df)


def print_dm_table(dm_df, title):
    print(f"\n{'=' * 98}")
    print(title)
    print(f"{'=' * 98}")

    hdr = (f"{'Scheme A':<25} {'Scheme B':<25} "
           f"{'DM stat':>10} {'p-value':>10} {'Bonf. p':>10} {'Sig':>6}")
    print(hdr)
    print("-" * len(hdr))

    for _, r in dm_df.iterrows():
        sig = "***" if r['significant'] else ""
        dm_s = f"{r['dm_stat']:>10.3f}" if np.isfinite(r['dm_stat']) else f"{'N/A':>10}"
        pv_s = f"{r['p_value']:>10.4f}" if np.isfinite(r['p_value']) else f"{'N/A':>10}"
        bp_s = f"{r['bonferroni_p']:>10.4f}" if np.isfinite(r['bonferroni_p']) else f"{'N/A':>10}"
        print(f"{r['scheme_a']:<25} {r['scheme_b']:<25} {dm_s} {pv_s} {bp_s} {sig:>6}")


def print_mcs(mcs, title):
    print(f"\n{'=' * 78}")
    print(f"{title} (alpha={mcs['alpha']})")
    print(f"{'=' * 78}")

    print(f"\nMCS members: {', '.join(mcs['mcs_members'])}")
    print(f"\nAll p-values:")
    for scheme, pv in sorted(mcs['p_values'].items(), key=lambda x: -x[1]):
        tag = " [IN MCS]" if scheme in mcs['mcs_members'] else ""
        print(f"  {scheme:<30} p = {pv:.4f}{tag}")

    if mcs['elimination_order']:
        print(f"\nElimination order:")
        for i, (scheme, p) in enumerate(mcs['elimination_order']):
            print(f"  {i+1}. Removed {scheme} (p = {p:.4f})")


def print_pnl(pnl_df, title):
    print(f"\n{'=' * 98}")
    print(title)
    print(f"{'=' * 98}")

    hdr = (f"{'Scheme':<30} {'Gross%':>10} {'Cost%':>10} "
           f"{'Net%':>10} {'Trades':>8} {'Sharpe':>8} {'Hit%':>8}")
    print(hdr)
    print("-" * len(hdr))

    for _, r in pnl_df.sort_values('net_pnl_pct', ascending=False).iterrows():
        sr = f"{r['sharpe_ratio']:>8.4f}" if np.isfinite(r['sharpe_ratio']) else f"{'N/A':>8}"
        hr = f"{r['hit_rate']*100:>7.1f}%" if np.isfinite(r['hit_rate']) else f"{'N/A':>8}"
        print(
            f"{r['scheme']:<30} {r['gross_pnl_pct']:>10.4f} "
            f"{r['cost_pct']:>10.4f} {r['net_pnl_pct']:>10.4f} "
            f"{r['n_trades']:>8d} {sr} {hr}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 4: Stratified Analysis & Statistical Testing",
    )
    parser.add_argument(
        "--data-cache", default=None,
        help="Binned data pickle (default: Phase 2/psa_2016_binned.pkl)",
    )
    parser.add_argument(
        "--phase3-results", default=None,
        help="Phase 3 orchestrator_results.json",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--min-train-days", type=int, default=20)
    parser.add_argument(
        "--no-custom", action="store_true",
        help="Exclude Phase 3 custom schemes",
    )
    parser.add_argument("--mcs-bootstrap", type=int, default=1000)
    parser.add_argument("--skip-pnl", action="store_true")
    args = parser.parse_args()

    phase4_dir = Path(__file__).resolve().parent
    project_dir = phase4_dir.parent

    cache_path = args.data_cache or str(
        project_dir / "Phase 2" / "psa_2016_binned.pkl"
    )
    p3_path = args.phase3_results or str(
        project_dir / "Phase 3" / "orchestrator_results.json"
    )
    out_dir = Path(args.output_dir) if args.output_dir else phase4_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Phase 4: Stratified Analysis & Statistical Testing")
    print("=" * 78)

    # --- Load data ---------------------------------------------------------
    print(f"\nLoading binned data from {cache_path}")
    with open(cache_path, 'rb') as f:
        daily_data = pickle.load(f)
    print(f"Loaded {len(daily_data)} trading days")

    p3_file = None if args.no_custom else p3_path
    scheme_specs = load_scheme_specs(p3_file)
    names = [s['name'] for s in scheme_specs]
    print(f"Schemes ({len(scheme_specs)}): {', '.join(names)}")

    # --- Step 1: evaluation with metadata ----------------------------------
    print(f"\n{'=' * 78}")
    print("Step 1: Expanding-window evaluation with metadata")
    print(f"{'=' * 78}")
    t0 = time.time()
    pred_df = build_prediction_frame(
        daily_data, scheme_specs, min_train_days=args.min_train_days,
    )
    eval_time = time.time() - t0
    print(f"\nCompleted in {eval_time:.1f}s  |  {len(pred_df):,} predictions")

    pred_df = add_day_strata(pred_df, daily_data, args.min_train_days)

    # --- Step 2: overall R-squared ----------------------------------------
    r2_overall = compute_stratified_r2(pred_df)
    print_r2_table(r2_overall, "Overall OOS R-squared")

    # --- Step 3: stratified R-squared -------------------------------------
    strata_r2 = {}
    for col, label in [('time_of_day', 'Time of Day'),
                       ('vol_quartile', 'Volatility Quartile'),
                       ('spread_quartile', 'Spread Quartile')]:
        r2 = compute_stratified_r2(pred_df, col)
        strata_r2[col] = r2
        print_r2_table(r2, f"Stratified OOS R-squared by {label}")

    # --- Step 4: DM tests --------------------------------------------------
    print(f"\n{'=' * 78}")
    print("Step 4: Diebold-Mariano Pairwise Tests")
    print(f"{'=' * 78}")
    dm_results = {}
    for h in [1, 5, 10]:
        dm = pairwise_dm_tests(pred_df, h)
        dm_results[h] = dm
        n_sig = int(dm['significant'].sum())
        print(f"  h={h}: {n_sig}/{len(dm)} significant (Bonferroni)")
    print_dm_table(dm_results[1], "DM Tests (h=1 min)")

    # --- Step 5: MCS -------------------------------------------------------
    print(f"\n{'=' * 78}")
    print("Step 5: Model Confidence Set (Hansen-Lunde-Nason 2011)")
    print(f"{'=' * 78}")
    mcs_results = {}
    for h in [1, 5, 10]:
        print(f"\nComputing MCS for h={h} "
              f"({args.mcs_bootstrap} bootstrap reps)...")
        t0 = time.time()
        mcs = model_confidence_set(
            pred_df, h, n_bootstrap=args.mcs_bootstrap,
        )
        print(f"  Done in {time.time() - t0:.1f}s")
        mcs_results[h] = mcs
        print_mcs(mcs, f"MCS (h={h} min)")

    # --- Step 6: PnL -------------------------------------------------------
    pnl_results = {}
    if not args.skip_pnl:
        print(f"\n{'=' * 78}")
        print("Step 6: PnL Simulation")
        print(f"{'=' * 78}")
        for h in [1, 5, 10]:
            pnl = simulate_pnl(pred_df, horizon=h)
            pnl_results[h] = pnl
            print_pnl(pnl, f"PnL (h={h} min, threshold=0)")

    # --- Save results ------------------------------------------------------
    output = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'n_schemes': len(scheme_specs),
        'scheme_names': names,
        'n_predictions': len(pred_df),
        'eval_time_sec': round(eval_time, 1),
        'overall_r2': r2_overall.to_dict('records'),
        'stratified_r2': {
            k: v.to_dict('records') for k, v in strata_r2.items()
        },
        'dm_tests': {
            str(h): dm_results[h].to_dict('records') for h in [1, 5, 10]
        },
        'mcs': {
            str(h): {
                'members': mcs_results[h]['mcs_members'],
                'p_values': {
                    k: round(v, 6)
                    for k, v in mcs_results[h]['p_values'].items()
                },
                'alpha': mcs_results[h]['alpha'],
            }
            for h in [1, 5, 10]
        },
    }
    if pnl_results:
        output['pnl'] = {
            str(h): pnl_results[h].to_dict('records') for h in pnl_results
        }

    out_json = str(out_dir / "phase4_results.json")
    with open(out_json, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {out_json}")

    pred_path = str(out_dir / "prediction_frame.pkl")
    pred_df.to_pickle(pred_path)
    print(f"Prediction frame saved to {pred_path}")

    # --- Optional heatmaps ------------------------------------------------
    try:
        _generate_heatmaps(pred_df, out_dir)
    except ImportError:
        print("\nmatplotlib not available — skipping heatmaps")

    print(f"\nPhase 4 complete.")


def _generate_heatmaps(pred_df, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for col, label in [('time_of_day', 'Time of Day'),
                       ('vol_quartile', 'Volatility Quartile'),
                       ('spread_quartile', 'Spread Quartile')]:
        r2_df = compute_stratified_r2(pred_df, col)

        for h in sorted(pred_df['horizon'].unique()):
            sub = r2_df[r2_df['horizon'] == h]
            if len(sub) == 0:
                continue

            piv = sub.pivot(index='scheme', columns='stratum', values='oos_r2')

            fig, ax = plt.subplots(figsize=(max(8, len(piv.columns) * 2), 6))
            im = ax.imshow(piv.values, cmap='RdYlGn', aspect='auto')

            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels(piv.columns, rotation=45, ha='right')
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels(piv.index)

            for i in range(len(piv.index)):
                for j in range(len(piv.columns)):
                    v = piv.values[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.6f}", ha='center',
                                va='center', fontsize=7)

            plt.colorbar(im, label='OOS R-squared')
            ax.set_title(f'OOS R-squared by {label} (h={h} min)')
            plt.tight_layout()

            fname = f"heatmap_{col}_h{h}.png"
            fig.savefig(str(Path(out_dir) / fname), dpi=150)
            plt.close(fig)
            print(f"  Saved {fname}")


if __name__ == "__main__":
    main()
