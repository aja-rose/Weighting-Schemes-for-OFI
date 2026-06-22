#!/usr/bin/env python3
"""
Phase 3: Agentic Orchestration System — iterative hypothesis generation.

Main loop:
  1. Load Phase 2 baseline results
  2. Call Hypothesis Agent (Claude API) to propose new schemes
  3. Validate proposals (Code Validator)
  4. Compute weighted OFI and evaluate (Data Agent)
  5. Merge results and check convergence
  6. Repeat until convergence or max_rounds

Convergence: top-ranked scheme at h=1 min is the same for 2 consecutive rounds.

Usage:
    # Full run with Claude API
    python3 orchestrator.py

    # Quick test (fewer days)
    python3 orchestrator.py --max-days 50

    # Custom data directory
    python3 orchestrator.py --data-dir /path/to/LOBSTER_data

    # Dry run: validate pipeline without API call (uses built-in test proposals)
    python3 orchestrator.py --dry-run
"""

import sys
import os
import json
import time
import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
_phase2 = str(Path(__file__).resolve().parent.parent / "Phase 2")
if _phase2 not in sys.path:
    sys.path.insert(0, _phase2)

from code_validator import validate_proposals
from data_agent import evaluate_custom_schemes, merge_results
from hypothesis_agent import call_hypothesis_agent, parse_proposals
from time_aggregation import load_all_days


DEFAULT_DATA_DIR = str(
    Path(__file__).resolve().parent.parent
    / "LOBSTER_Sample"
    / "_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10"
)

DEFAULT_BASELINE_JSON = str(
    Path(__file__).resolve().parent.parent
    / "Phase 2" / "evaluation_results.json"
)


DRY_RUN_PROPOSALS = [
    {
        "name": "inverse_level_squared",
        "description": "w_k proportional to 1/k^2 — steeper top-of-book concentration than inverse_level",
        "code": (
            "def compute_weights(n_levels):\n"
            "    import numpy as np\n"
            "    w = 1.0 / np.arange(1, n_levels + 1) ** 2\n"
            "    return w / w.sum()\n"
        ),
        "basis": "inverse_level ranks #2; squaring may improve top-of-book concentration",
    },
    {
        "name": "exp_decay_steep",
        "description": "Exponential decay with lambda=1.0 for aggressive top-of-book weighting",
        "code": (
            "def compute_weights(n_levels):\n"
            "    import numpy as np\n"
            "    w = np.exp(-1.0 * np.arange(1, n_levels + 1))\n"
            "    return w / w.sum()\n"
        ),
        "basis": "exponential_decay leads at h=1 with tuned lambda ~0.3; steeper decay may improve short-horizon prediction",
    },
    {
        "name": "top3_equal",
        "description": "Equal weight on levels 1-3 only, zero on levels 4-10",
        "code": (
            "def compute_weights(n_levels):\n"
            "    import numpy as np\n"
            "    w = np.zeros(n_levels)\n"
            "    w[:3] = 1.0 / 3.0\n"
            "    return w\n"
        ),
        "basis": "All top schemes concentrate weight on levels 1-3; deeper levels may add noise",
    },
]


def extract_ticker(data_dir: str) -> str:
    dirname = Path(data_dir).name
    m = re.search(r'__([A-Z]+)_\d{4}', dirname)
    if m:
        return m.group(1)
    parts = dirname.split('_')
    for p in parts:
        if p.isalpha() and p.isupper() and 1 <= len(p) <= 5:
            return p
    return "UNKNOWN"


def load_baseline_results(json_path: str) -> Dict:
    """Load Phase 2 evaluation results JSON."""
    with open(json_path) as f:
        return json.load(f)


def check_convergence(
    round_results: List[Dict],
    horizon: int = 1,
) -> bool:
    """
    Check if the top-ranked scheme at the given horizon is the same
    for the last 2 consecutive rounds.
    """
    if len(round_results) < 2:
        return False

    def top_scheme(results):
        rankings = results.get('rankings', {})
        h_rankings = rankings.get(str(horizon), [])
        if h_rankings:
            return h_rankings[0]['scheme']
        return None

    last = top_scheme(round_results[-1])
    prev = top_scheme(round_results[-2])

    return last is not None and last == prev


def run_orchestrator(
    data_dir: str = DEFAULT_DATA_DIR,
    baseline_json: str = DEFAULT_BASELINE_JSON,
    max_rounds: int = 5,
    max_days: Optional[int] = None,
    min_train_days: int = 20,
    dry_run: bool = False,
    model: str = "claude-sonnet-4-6",
    output_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    """
    Run the agentic orchestration loop.

    Parameters
    ----------
    data_dir : str
        LOBSTER data directory.
    baseline_json : str
        Path to Phase 2 evaluation_results.json.
    max_rounds : int
        Maximum number of hypothesis-evaluation rounds.
    max_days : int, optional
        Limit trading days for quick testing.
    min_train_days : int
    dry_run : bool
        If True, use built-in test proposals instead of calling Claude API.
    model : str
        Claude model to use for hypothesis generation.
    output_dir : str, optional
        Directory for output files.
    verbose : bool

    Returns
    -------
    dict with keys:
        final_results : merged evaluation results
        all_rounds    : list of per-round results
        converged     : bool
        n_rounds      : int
        all_proposals : list of all proposals across rounds
    """
    if output_dir is None:
        output_dir = str(Path(__file__).resolve().parent)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ticker = extract_ticker(data_dir)

    print("=" * 70)
    print(f"Phase 3: Agentic Orchestration — {ticker}")
    print("=" * 70)
    print(f"Data: {Path(data_dir).name}")
    print(f"Baseline: {baseline_json}")
    print(f"Max rounds: {max_rounds}")
    print(f"Mode: {'DRY RUN (built-in proposals)' if dry_run else 'LIVE (Claude API)'}")
    if not dry_run:
        print(f"Model: {model}")
    print()

    # --- Load baseline results ---
    baseline = load_baseline_results(baseline_json)
    if verbose:
        print("Phase 2 baseline rankings (h=1 min):")
        for entry in baseline.get('rankings', {}).get('1', []):
            print(f"  {entry['scheme']}: {entry['oos_r2']:+.8f}")
        print()

    # --- Load LOBSTER data ---
    print("Loading data for custom scheme evaluation...")
    t0 = time.time()
    cache_path = str(out_path / f"{ticker.lower()}_binned.pkl")
    daily_data = load_all_days(data_dir, cache_path=cache_path)
    if max_days:
        dates = sorted(daily_data.keys())[:max_days]
        daily_data = {d: daily_data[d] for d in dates}
    print(f"Data loaded: {len(daily_data)} days in {time.time()-t0:.1f}s\n")

    # Prepare training data for code validation (use first 1000 bins)
    all_dates = sorted(daily_data.keys())
    sample_ofi, sample_bid, sample_ask, sample_ret = [], [], [], []
    for d in all_dates[:5]:
        df = daily_data[d]
        sample_ofi.append(df[[f'OFI_{k}' for k in range(1, 11)]].values)
        sample_bid.append(df[[f'bid_size_{k}' for k in range(1, 11)]].values)
        sample_ask.append(df[[f'ask_size_{k}' for k in range(1, 11)]].values)
        sample_ret.append(df['return_1'].values)
    val_ofi = np.vstack(sample_ofi)
    val_bid = np.vstack(sample_bid)
    val_ask = np.vstack(sample_ask)
    val_ret = np.concatenate(sample_ret)

    # --- Orchestration loop ---
    current_results = {
        'oos_r2': baseline['oos_r2'],
        'rankings': baseline['rankings'],
        'weight_summaries': {},
    }
    all_round_results = [current_results]
    all_proposals = []
    all_rejected = []
    prior_names = []
    converged = False

    for round_num in range(1, max_rounds + 1):
        print("=" * 70)
        print(f"Round {round_num}/{max_rounds}")
        print("=" * 70)

        # --- 1. Hypothesis Agent ---
        print("\n[1/4] Hypothesis Agent: generating proposals...")
        t0 = time.time()

        if dry_run:
            if round_num == 1:
                proposals = DRY_RUN_PROPOSALS
            else:
                print("  No more dry-run proposals available. Stopping.")
                break
        else:
            try:
                proposals = call_hypothesis_agent(
                    current_results,
                    round_num,
                    rejected=all_rejected if all_rejected else None,
                    prior_proposals=prior_names if prior_names else None,
                    model=model,
                )
            except Exception as e:
                print(f"  ERROR: Hypothesis Agent failed: {e}")
                print("  Stopping orchestration loop.")
                break

        print(f"  Generated {len(proposals)} proposals in {time.time()-t0:.1f}s:")
        for p in proposals:
            print(f"    - {p['name']}: {p['description']}")
        print()

        # --- 2. Code Validator ---
        print("[2/4] Code Validator: validating proposals...")
        approved, rejected = validate_proposals(
            proposals, n_levels=10,
            ofi_train=val_ofi, bid_sizes_train=val_bid,
            ask_sizes_train=val_ask, returns_train=val_ret,
        )

        for a in approved:
            print(f"  APPROVED: {a['name']}")
            w = a['weights']
            print(f"    Weights: [{', '.join(f'{v:.4f}' for v in w)}]")
        for r in rejected:
            print(f"  REJECTED: {r['name']} — {r['reason']}")

        all_rejected.extend(rejected)
        prior_names.extend(p['name'] for p in proposals)

        if not approved:
            print("\n  No approved proposals this round. Continuing to next round.")
            all_proposals.extend(proposals)
            continue

        all_proposals.extend(proposals)
        print()

        # --- 3 & 4. Data Agent + Evaluation ---
        print(f"[3/4] Data Agent + Evaluation: evaluating {len(approved)} schemes...")
        t0 = time.time()

        new_results = evaluate_custom_schemes(
            daily_data, approved,
            min_train_days=min_train_days,
            verbose=verbose,
        )

        eval_time = time.time() - t0
        print(f"\n  Evaluation completed in {eval_time:.1f}s")
        print(f"  New scheme OOS R² (h=1):")
        for name, h_vals in new_results['oos_r2'].items():
            r2 = h_vals.get(1, np.nan)
            print(f"    {name}: {r2:+.8f}" if np.isfinite(r2) else f"    {name}: N/A")
        print()

        # --- 5. Merge and check convergence ---
        print("[4/4] Merging results and checking convergence...")
        current_results = merge_results(baseline, new_results)

        # Also include prior rounds' new schemes in the merged results
        for prior_round in all_round_results[1:]:
            for scheme, h_vals in prior_round.get('oos_r2', {}).items():
                if scheme not in current_results['oos_r2']:
                    current_results['oos_r2'][scheme] = h_vals

        # Rebuild rankings with all schemes
        all_r2 = current_results['oos_r2']
        horizons = sorted(set(
            int(h) for h_vals in all_r2.values() for h in h_vals
        ))
        for h in horizons:
            ranked = sorted(
                [(s, all_r2[s].get(str(h), np.nan)) for s in all_r2
                 if all_r2[s].get(str(h)) is not None
                 and np.isfinite(all_r2[s].get(str(h), np.nan))],
                key=lambda x: x[1],
                reverse=True,
            )
            current_results['rankings'][str(h)] = [
                {'scheme': s, 'oos_r2': round(r2, 8)} for s, r2 in ranked
            ]

        all_round_results.append(current_results)

        print(f"\n  Updated rankings (h=1 min):")
        for entry in current_results['rankings'].get('1', []):
            print(f"    {entry['scheme']}: {entry['oos_r2']:+.8f}")

        if check_convergence(all_round_results, horizon=1):
            top = current_results['rankings']['1'][0]['scheme']
            print(f"\n  CONVERGED: '{top}' is top-ranked for 2 consecutive rounds.")
            converged = True
            break
        else:
            print(f"\n  Not converged yet. Continuing to round {round_num + 1}...")
        print()

    # --- Save final results ---
    print("\n" + "=" * 70)
    print("Final Results")
    print("=" * 70)

    final = current_results
    print(f"\nConverged: {converged}")
    print(f"Rounds completed: {len(all_round_results) - 1}")
    print(f"Total proposals: {len(all_proposals)}")
    print(f"Approved: {len(all_proposals) - len(all_rejected)}")
    print(f"Rejected: {len(all_rejected)}")

    print(f"\nFinal rankings (h=1 min):")
    for i, entry in enumerate(final['rankings'].get('1', [])):
        marker = " <-- WINNER" if i == 0 else ""
        print(f"  {i+1}. {entry['scheme']}: {entry['oos_r2']:+.8f}{marker}")

    # Save to JSON
    output = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'ticker': ticker,
        'mode': 'dry_run' if dry_run else 'live',
        'model': model if not dry_run else None,
        'converged': converged,
        'n_rounds': len(all_round_results) - 1,
        'max_rounds': max_rounds,
        'final_results': final,
        'proposals': [
            {k: v for k, v in p.items() if k != 'weights'}
            for p in all_proposals
        ],
        'rejected': [
            {'name': r.get('name'), 'reason': r.get('reason')}
            for r in all_rejected
        ],
    }

    output_path = str(out_path / "orchestrator_results.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    # Save per-round history
    history_path = str(out_path / "round_history.json")
    history = []
    for i, r in enumerate(all_round_results):
        history.append({
            'round': i,
            'rankings_h1': r.get('rankings', {}).get('1', []),
        })
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Round history saved to {history_path}")

    return {
        'final_results': final,
        'all_rounds': all_round_results,
        'converged': converged,
        'n_rounds': len(all_round_results) - 1,
        'all_proposals': all_proposals,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: Agentic Orchestration System"
    )
    parser.add_argument(
        "--data-dir", default=DEFAULT_DATA_DIR,
        help="LOBSTER data directory",
    )
    parser.add_argument(
        "--baseline-json", default=DEFAULT_BASELINE_JSON,
        help="Path to Phase 2 evaluation_results.json",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=5,
        help="Maximum hypothesis-evaluation rounds (default: 5)",
    )
    parser.add_argument(
        "--max-days", type=int, default=None,
        help="Limit trading days for quick testing",
    )
    parser.add_argument(
        "--min-train-days", type=int, default=20,
        help="Minimum training days before first OOS prediction",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Use built-in test proposals instead of Claude API",
    )
    parser.add_argument(
        "--model", default="claude-sonnet-4-6",
        help="Claude model for hypothesis generation",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory (default: Phase 3 directory)",
    )
    args = parser.parse_args()

    run_orchestrator(
        data_dir=args.data_dir,
        baseline_json=args.baseline_json,
        max_rounds=args.max_rounds,
        max_days=args.max_days,
        min_train_days=args.min_train_days,
        dry_run=args.dry_run,
        model=args.model,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
