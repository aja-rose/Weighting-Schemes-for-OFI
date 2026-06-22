from __future__ import annotations

import json
import re

import numpy as np

SYSTEM_PROMPT = """\
You are an expert in market microstructure and order flow imbalance (OFI) research.

Your task: propose novel weighting schemes for multi-level OFI aggregation. \
The pipeline decomposes OFI into three signal types (trade, cancel, submit) at \
K = 10 price levels. Each signal type is weighted independently (Approach A), \
and a second-stage OLS regression combines the three aggregate signals.

Each proposal must define a Python function:
    compute_weights(n_levels, *, ofi_train=None, returns_train=None,
                    bid_sizes_train=None, ask_sizes_train=None)
returning an ndarray of shape (K,) with non-negative weights summing to 1.

The same function is applied to each signal type independently.

Only numpy and math are available. Output a JSON array of 1-3 proposals, \
each with keys: "name" (snake_case), "description", "code", "basis" \
(economic rationale).

Focus on:
- Novel parametric decay shapes not in the standard menu
- Conditional schemes (e.g. different decay based on queue imbalance)
- Hybrid approaches (e.g. PCA-informed parametric)
- Data-dependent weights using training statistics

Avoid duplicating existing schemes: equal_weight, pca_integrated, power_law, \
exponential_decay, volume_proportional, queue_proportional, pls_weighting, \
elastic_net, ridge, lasso.
"""


def build_hypothesis_prompt(
    round_results: list,
    round_num: int,
    rejected: list[dict] | None = None,
    stratified_patterns: str | None = None,
) -> str:
    """Build the user-message prompt with prior results and patterns."""
    parts = [f"Round {round_num} of the agentic hypothesis loop.\n"]

    if round_results:
        parts.append("## Current Rankings (validation OOS R²)\n")
        parts.append(
            f"{'Scheme':<30} {'Trade':>8} {'Cancel':>8} {'Submit':>8} {'Combined':>10}"
        )

        for rr in round_results:
            if not hasattr(rr, "results"):
                continue
            for res in sorted(rr.results, key=lambda r: r.oos_r2_combined, reverse=True):
                parts.append(
                    f"{res.scheme_name:<30} "
                    f"{res.oos_r2_per_type.get('trade', float('nan')):>8.4f} "
                    f"{res.oos_r2_per_type.get('cancel', float('nan')):>8.4f} "
                    f"{res.oos_r2_per_type.get('submit', float('nan')):>8.4f} "
                    f"{res.oos_r2_combined:>10.4f}"
                )

        parts.append("")

        latest = round_results[-1]
        if hasattr(latest, "results") and latest.results:
            top = max(latest.results, key=lambda r: r.oos_r2_combined)
            parts.append(f"## Top scheme: {top.scheme_name}")
            parts.append(f"Trade weights: {np.array2string(top.weights_trade, precision=4)}")
            parts.append(f"Cancel weights: {np.array2string(top.weights_cancel, precision=4)}")
            parts.append(f"Submit weights: {np.array2string(top.weights_submit, precision=4)}")
            parts.append(f"Stage-2 beta: {np.array2string(top.beta, precision=4)}")
            parts.append("")

            trade_r2s = {r.scheme_name: r.oos_r2_per_type.get("trade", np.nan) for r in latest.results}
            cancel_r2s = {r.scheme_name: r.oos_r2_per_type.get("cancel", np.nan) for r in latest.results}
            best_trade = max(trade_r2s, key=trade_r2s.get)
            best_cancel = max(cancel_r2s, key=cancel_r2s.get)
            if best_trade != best_cancel:
                parts.append(
                    f"Pattern: trade OFI favours '{best_trade}' but cancel OFI favours '{best_cancel}'. "
                    "Consider signal-type-aware decay."
                )

    if rejected:
        parts.append("\n## Previously Rejected Proposals")
        for rej in rejected:
            parts.append(f"- {rej.get('name', '?')}: {rej.get('rejection_reason', 'unknown')}")
        parts.append("Do not repeat these.\n")

    if stratified_patterns:
        parts.append(f"\n## Stratified Performance (Agent 4 Evaluation)\n{stratified_patterns}\n")

    parts.append(
        "Propose 1-3 new weighting schemes. Return ONLY a JSON array of proposals."
    )

    return "\n".join(parts)


def call_hypothesis_agent(
    prompt: str,
    model: str = "claude-sonnet-4-6",
    system: str | None = None,
) -> str:
    """Call the Anthropic API. Returns raw response text.

    ``system`` overrides the default free-form ``SYSTEM_PROMPT`` so callers (e.g.
    the v4 family-selection agent in ``src/v4/agent_search.py``) can supply their
    own instructions without duplicating the Anthropic client plumbing.
    """
    import anthropic

    client = anthropic.Anthropic()
    message = client.messages.create(
        model=model,
        max_tokens=2048,
        system=system if system is not None else SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def parse_proposals(response: str) -> list[dict]:
    """Extract JSON array of proposals from LLM response."""
    # Try to find JSON array in markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", response, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        bracket_match = re.search(r"\[.*\]", response, re.DOTALL)
        if bracket_match:
            text = bracket_match.group(0)
        else:
            return []

    try:
        proposals = json.loads(text)
    except json.JSONDecodeError:
        text_cleaned = re.sub(r",\s*\]", "]", text)
        text_cleaned = re.sub(r",\s*}", "}", text_cleaned)
        try:
            proposals = json.loads(text_cleaned)
        except json.JSONDecodeError:
            return []

    if not isinstance(proposals, list):
        return []

    valid = []
    required_keys = {"name", "code"}
    for p in proposals:
        if isinstance(p, dict) and required_keys.issubset(p.keys()):
            valid.append(p)

    return valid


DRY_RUN_PROPOSALS = [
    {
        "name": "inverse_level_squared",
        "description": "Power-law decay with alpha=2, concentrating weight heavily at top of book.",
        "code": (
            "def compute_weights(n_levels, **kwargs):\n"
            "    import numpy as np\n"
            "    k = np.arange(1, n_levels + 1, dtype=float)\n"
            "    w = 1.0 / (k ** 2)\n"
            "    return w / w.sum()\n"
        ),
        "basis": "Aggressive concentration at top of book, testing whether deeper levels are noise.",
    },
    {
        "name": "exp_decay_steep",
        "description": "Steep exponential decay with lambda=1.0.",
        "code": (
            "def compute_weights(n_levels, **kwargs):\n"
            "    import numpy as np\n"
            "    k = np.arange(n_levels, dtype=float)\n"
            "    w = np.exp(-1.0 * k)\n"
            "    return w / w.sum()\n"
        ),
        "basis": "Faster exponential concentration than standard grid search typically finds.",
    },
    {
        "name": "top3_equal",
        "description": "Equal weight on top 3 levels only, zero elsewhere.",
        "code": (
            "def compute_weights(n_levels, **kwargs):\n"
            "    import numpy as np\n"
            "    w = np.zeros(n_levels)\n"
            "    w[:3] = 1.0 / 3.0\n"
            "    return w\n"
        ),
        "basis": "Sparse scheme testing whether only the top 3 levels carry signal.",
    },
]
