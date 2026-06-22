"""
Orchestrator Agent — main loop coordinating the four-agent OFI weighting system.

Convergence criterion: iteration stops when the top-ranked scheme (by OOS R²)
is unchanged for 2 consecutive rounds, or max_iterations is reached.
This mirrors a simplified Model Confidence Set — if the winner stabilizes,
further refinement is unlikely to help.

For Managed Agents API deployment:
  - Replace direct function calls with agent.submit() / agent.poll()
  - Each sub-agent becomes a managed agent with the system prompts defined
    in their respective modules
  - The orchestrator becomes a coordinator agent that manages the loop
"""

import json
import os
import sys
from datetime import datetime

import Agents.hypothesis_agent as hypothesis_agent
import Agents.data_agent as data_agent
import Agents.evaluation_agent as evaluation_agent
import Agents.validator as validator
from Agents.mock_data import generate_mock_data


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "output")


def check_convergence(history: list[dict], patience: int = 2) -> bool:
    """
    Converged if the top scheme at r_1 horizon hasn't changed for `patience` rounds.
    """
    if len(history) < patience:
        return False
    recent_winners = [
        h["rankings"]["r_1"][0]["name"]
        for h in history[-patience:]
        if h.get("rankings", {}).get("r_1")
    ]
    return len(set(recent_winners)) == 1 and len(recent_winners) == patience


def print_iteration_summary(iteration: int, results: dict):
    """Pretty-print the round summary."""
    print(f"\n{'='*60}")
    print(f"  ITERATION {iteration} RESULTS")
    print(f"{'='*60}")

    for horizon in ["r_1", "r_5", "r_10"]:
        rankings = results.get("rankings", {}).get(horizon, [])
        if rankings:
            print(f"\n  {horizon} horizon — top 3:")
            for i, r in enumerate(rankings[:3]):
                r2 = r.get("oos_r_squared")
                r2_str = f"{r2:.6f}" if r2 is not None else "N/A"
                print(f"    {i+1}. {r['name']:30s}  OOS R² = {r2_str}")

    patterns = results.get("strata_patterns", [])
    if patterns:
        print(f"\n  Detected patterns:")
        for p in patterns:
            print(f"    - {p['scheme']}: {p['pattern']} "
                  f"(best Q{p['best_quartile']}, spread={p['r2_spread']:.4f})")


def run_pipeline(max_iterations: int = 3, n_steps: int = 100, seed: int = 42):
    """
    Main orchestration loop.

    1. Generate mock data (or load real data)
    2. For each iteration:
       a. Hypothesis Agent proposes schemes
       b. Data Agent computes weighted OFI signals
       c. Evaluation Agent runs regressions and ranks
       d. Check convergence
    """
    print("="*60)
    print("  OFI WEIGHTING SCHEME RESEARCH PIPELINE")
    print(f"  Started: {datetime.now().isoformat()}")
    print(f"  Max iterations: {max_iterations}")
    print("="*60)

    # Step 0: Generate data
    print("\n[Orchestrator] Generating mock LOB data...")
    data = generate_mock_data(n_steps=n_steps, seed=seed)
    print(f"  OFI matrix: {data['ofi'].shape}")
    print(f"  Horizons: {data['horizons']}")

    history = []
    all_tested_schemes = {}

    for iteration in range(max_iterations):
        print(f"\n{'─'*60}")
        print(f"[Orchestrator] Starting iteration {iteration}")
        print(f"{'─'*60}")

        # Step 1: Hypothesis Agent proposes schemes
        print("\n[Hypothesis Agent] Proposing schemes...")
        prior_results = history[-1] if history else None
        proposals = hypothesis_agent.run(prior_results=prior_results, iteration=iteration)
        print(f"  Proposed {len(proposals)} schemes:")
        for s in proposals:
            print(f"    - {s['name']}: {s['description']}")

        # Step 1b: Code Validator validates proposals
        print("\n[Code Validator] Validating proposals...")
        validation_result = validator.run(proposals, n_levels=data["ofi"].shape[1])
        approved_schemes = validation_result["approved"]

        if not approved_schemes:
            print("  WARNING: No schemes passed validation; falling back to standard schemes")
            approved_schemes = hypothesis_agent.propose_round_1()

        for s in approved_schemes:
            all_tested_schemes[s["name"]] = s

        # Step 2: Data Agent computes signals
        print("\n[Data Agent] Computing weighted OFI signals...")
        signal_paths = data_agent.run(
            schemes=approved_schemes,
            ofi=data["ofi"],
            lob_data=data["lob"],
            metadata=data["metadata"],
        )
        print(f"  Wrote {len(signal_paths)} signal files")

        # Step 3: Evaluation Agent runs regressions
        print("\n[Evaluation Agent] Running stratified evaluation...")
        results = evaluation_agent.run(
            signal_paths=signal_paths,
            forward_returns=data["forward_returns"],
            metadata=data["metadata"],
            horizons=data["horizons"],
        )

        history.append(results)
        print_iteration_summary(iteration, results)

        # Step 4: Check convergence
        if check_convergence(history, patience=2):
            print(f"\n[Orchestrator] Converged after {iteration + 1} iterations.")
            print(f"  Stable winner: {results['rankings']['r_1'][0]['name']}")
            break
    else:
        print(f"\n[Orchestrator] Reached max iterations ({max_iterations}).")

    # Final summary
    final = history[-1]
    print(f"\n{'='*60}")
    print("  FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  Total iterations: {len(history)}")
    print(f"  Total schemes tested: {len(all_tested_schemes)}")

    winner = final["rankings"]["r_1"][0]
    print(f"\n  Best scheme (r_1): {winner['name']}")
    print(f"  OOS R²: {winner.get('oos_r_squared')}")

    # Save final report
    report = {
        "timestamp": datetime.now().isoformat(),
        "iterations": len(history),
        "schemes_tested": list(all_tested_schemes.keys()),
        "final_rankings": final["rankings"],
        "convergence_history": [
            {
                "iteration": i,
                "winner_r1": h["rankings"]["r_1"][0]["name"]
                if h.get("rankings", {}).get("r_1") else None,
                "winner_r2": h["rankings"]["r_1"][0].get("oos_r_squared")
                if h.get("rankings", {}).get("r_1") else None,
            }
            for i, h in enumerate(history)
        ],
        "strata_patterns": final.get("strata_patterns", []),
        "notes": "Validation added: all hypothesized schemes are validated before evaluation",
    }

    report_path = os.path.join(RESULTS_DIR, "final_report.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report saved to: {report_path}")

    return report


if __name__ == "__main__":
    max_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    run_pipeline(max_iterations=max_iter)
