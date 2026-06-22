"""
Hypothesis Agent — proposes OFI weighting schemes.

Round 1: returns the seven standard schemes.
Subsequent rounds: reads prior evaluation results and proposes refined schemes
based on detected patterns (e.g., liquidity-conditional hybrids, tuned lambdas).

In a Managed Agents deployment, this becomes an LLM agent with the system prompt
below. For the prototype, the refinement logic is rule-based.
"""

import json
from Agents.weighting_schemes import all_schemes_json, SCHEME_REGISTRY

# --- System prompt for future LLM-based Hypothesis Agent ---
SYSTEM_PROMPT = """You are the Hypothesis Agent in an OFI weighting research system.

Your job: propose weighting schemes for aggregating 10-level order flow imbalance.

ROUND 1:
Return the seven standard schemes as a JSON array:
  equal, inverse_level, exponential_decay, volume_proportional,
  queue_proportional, learned, pca_integrated

SUBSEQUENT ROUNDS:
You receive prior evaluation results as JSON. Analyze patterns:
1. Which schemes scored highest OOS R² overall?
2. Do any schemes dominate in specific strata (liquidity, time-of-day, volatility)?
3. Are there parameter sensitivity patterns (e.g., lambda in exponential decay)?

Then propose 1-3 NEW or REFINED schemes. Examples:
- "exponential_decay_fast" with lambda=0.5 if the steep-decay pattern helps
- "liquidity_conditional" that uses volume_proportional for illiquid stocks,
  exponential_decay for liquid ones
- "hybrid_top3" that averages the top 3 schemes' weights

OUTPUT FORMAT:
[
  {
    "name": "scheme_name",
    "description": "what it does",
    "params": {"key": value},
    "basis": "why you proposed this based on prior results"
  }
]
"""


def propose_round_1() -> list[dict]:
    """Return all standard schemes for the first evaluation round."""
    schemes = all_schemes_json()
    for s in schemes:
        s["basis"] = "standard_benchmark"
        # For standard schemes, include the code for consistency
        s["code"] = _get_standard_code(s["name"])
    return schemes


def _get_standard_code(scheme_name: str) -> str:
    """Return the code implementation for standard schemes."""
    codes = {
        "equal": "w = np.ones(n_levels) / n_levels",
        "inverse_level": "w = 1.0 / np.arange(1, n_levels + 1)\nw /= w.sum()",
        "exponential_decay": "lam = 0.3\nw = np.exp(-lam * np.arange(1, n_levels + 1))\nw /= w.sum()",
        "volume_proportional": "w = np.ones(n_levels) / n_levels",  # placeholder; handled by context
        "queue_proportional": "w = np.ones(n_levels) / n_levels",  # placeholder; handled by context
        "learned": "w = np.ones(n_levels) / n_levels",  # placeholder; handled by context
        "pca_integrated": "w = np.ones(n_levels) / n_levels",  # placeholder; handled by context
    }
    return codes.get(scheme_name, "w = np.ones(n_levels) / n_levels")


def propose_refinements(prior_results: dict, iteration: int) -> list[dict]:
    """
    Rule-based refinement logic (stands in for LLM reasoning).

    Reads the evaluation summary and proposes new schemes based on patterns.
    """
    proposals = []
    rankings = prior_results.get("rankings", {}).get("r_1", [])
    patterns = prior_results.get("strata_patterns", [])

    if not rankings:
        return proposals

    top_scheme = rankings[0]["name"] if rankings else None
    top_r2 = rankings[0].get("oos_r_squared") if rankings else None

    # Strategy 1: If exponential_decay is top, try varying lambda
    if top_scheme == "exponential_decay":
        for lam in [0.1, 0.5, 0.7]:
            proposals.append({
                "name": f"exponential_decay_lam{lam}",
                "description": f"Exponential decay with lambda={lam}",
                "code": f"lam = {lam}\nw = np.exp(-lam * np.arange(1, n_levels + 1))\nw /= w.sum()",
                "basis": f"Top scheme is exponential_decay; testing lambda sensitivity",
            })

    # Strategy 2: If inverse_level is top, try power-law variants
    elif top_scheme == "inverse_level":
        proposals.append({
            "name": "inverse_level_squared",
            "description": "w_k ∝ 1/k² — steeper depth decay",
            "code": "w = 1.0 / np.arange(1, n_levels + 1) ** 2\nw /= w.sum()",
            "basis": "inverse_level leads; testing steeper decay",
        })
        proposals.append({
            "name": "inverse_level_cubed",
            "description": "w_k ∝ 1/k³ — very steep depth decay",
            "code": "w = 1.0 / np.arange(1, n_levels + 1) ** 3\nw /= w.sum()",
            "basis": "inverse_level leads; testing even steeper decay",
        })

    # Strategy 3: Try log-based weighting if power laws work
    if top_scheme and "inverse" in top_scheme:
        proposals.append({
            "name": "log_level",
            "description": "w_k ∝ 1/log(k+1) — softer decay than inverse",
            "code": "w = 1.0 / np.log(np.arange(1, n_levels + 1) + 1)\nw /= w.sum()",
            "basis": "Power-law weighting works; testing log alternative",
        })

    # Strategy 4: Liquidity-conditional hybrid if strata patterns found
    liq_patterns = [p for p in patterns if p["pattern"] == "liquidity_dependent"]
    if liq_patterns:
        best_pattern = max(liq_patterns, key=lambda p: p["r2_spread"])
        proposals.append({
            "name": "liquidity_conditional",
            "description": (
                f"Use {best_pattern['scheme']} for quartile {best_pattern['best_quartile']}, "
                f"equal weights for others"
            ),
            "code": f"# Note: conditional logic requires context; using fallback\nw = np.ones(n_levels) / n_levels",
            "basis": f"Detected liquidity-dependent R² spread of {best_pattern['r2_spread']:.4f}",
        })

    # Strategy 5: Ensemble of top 2 schemes (simple average)
    if len(rankings) >= 2:
        top2 = [r["name"] for r in rankings[:2]]
        proposals.append({
            "name": f"ensemble_avg_{top2[0][:8]}_{top2[1][:8]}",
            "description": f"50/50 blend of {top2[0]} and {top2[1]}",
            "code": "# Ensemble handled by data_agent; using equal weights here\nw = np.ones(n_levels) / n_levels",
            "basis": f"Blending top 2 schemes",
        })

    return proposals


def run(prior_results: dict = None, iteration: int = 0) -> list[dict]:
    """
    Main entry point.
    Returns list of scheme proposals as JSON-serializable dicts.
    """
    if iteration == 0 or prior_results is None:
        return propose_round_1()
    return propose_refinements(prior_results, iteration)


if __name__ == "__main__":
    print("=== Round 1 proposals ===")
    r1 = run(iteration=0)
    print(json.dumps(r1, indent=2))

    print("\n=== Refinement with mock prior results ===")
    mock_prior = {
        "rankings": {
            "r_1": [
                {"name": "exponential_decay", "oos_r_squared": 0.05},
                {"name": "inverse_level", "oos_r_squared": 0.04},
                {"name": "equal", "oos_r_squared": 0.02},
            ]
        },
        "strata_patterns": [
            {
                "scheme": "volume_proportional",
                "pattern": "liquidity_dependent",
                "best_quartile": 1,
                "worst_quartile": 4,
                "r2_spread": 0.03,
            }
        ],
    }
    r2 = run(prior_results=mock_prior, iteration=1)
    print(json.dumps(r2, indent=2))
