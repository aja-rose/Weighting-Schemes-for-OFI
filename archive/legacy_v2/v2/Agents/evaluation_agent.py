"""
Evaluation Agent — reads OFI signals, runs regressions, returns ranked results.

Loads weighted OFI arrays from output/, runs expanding-window regressions
against forward returns, computes stratified R², and returns a structured
JSON summary for the Orchestrator.
"""

import json
import os
import numpy as np
from Agents.evaluation import stratified_evaluation, compile_evaluation_summary


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

# --- System prompt for future LLM-based Evaluation Agent ---
SYSTEM_PROMPT = """You are the Evaluation Agent in an OFI weighting research system.

INPUT:
- Weighted OFI signal files in output/ (one JSON per scheme)
- Forward returns at horizons 1, 5, 10 minutes
- Metadata for stratification (liquidity quartile, time of day, volatility regime)

YOUR TASK:
1. Load each signal file from output/
2. For each scheme, run expanding-window OLS: r_{t+h} = α + β * weighted_OFI_t + ε
3. Compute out-of-sample R² (train on [0..t], predict t+1, aggregate)
4. Stratify R² by:
   - Liquidity quartile (1=most liquid, 4=least)
   - Time of day (open, midday, close)
   - Volatility regime (low, medium, high)
5. Rank schemes by OOS R² at each horizon

OUTPUT FORMAT:
{
  "rankings": {
    "r_1": [{"name": "...", "oos_r_squared": 0.05, ...}, ...],
    "r_5": [...],
    "r_10": [...]
  },
  "strata_patterns": [
    {"scheme": "...", "pattern": "liquidity_dependent", "best_quartile": 1, ...}
  ],
  "all_results": {
    "scheme_name": {
      "overall": {"r_1": {...}, ...},
      "by_liquidity": {...},
      "by_time_of_day": {...},
      "by_volatility": {...}
    }
  }
}
"""


def load_signals(signal_paths: list[str]) -> dict[str, np.ndarray]:
    """Load weighted OFI arrays from output JSON files."""
    signals = {}
    for path in signal_paths:
        with open(path) as f:
            data = json.load(f)
        name = data["scheme"]["name"]
        signals[name] = np.array(data["weighted_ofi"])
    return signals


def run(
    signal_paths: list[str],
    forward_returns: dict[str, np.ndarray],
    metadata: dict,
    horizons: list[int] = [1, 5, 10],
) -> dict:
    """
    Evaluate all schemes and return the summary JSON.
    """
    signals = load_signals(signal_paths)
    all_results = {}

    for name, weighted_ofi in signals.items():
        all_results[name] = stratified_evaluation(
            weighted_ofi, forward_returns, metadata, horizons
        )

    summary = compile_evaluation_summary(all_results, horizons)

    results_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary


if __name__ == "__main__":
    from Agents.mock_data import generate_mock_data
    import glob

    data = generate_mock_data()
    paths = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.json")))
    paths = [p for p in paths if "evaluation_results" not in p]

    if not paths:
        print("No signal files found. Run data_agent.py first.")
    else:
        summary = run(paths, data["forward_returns"], data["metadata"])
        print(json.dumps(summary["rankings"]["r_1"][:3], indent=2))
