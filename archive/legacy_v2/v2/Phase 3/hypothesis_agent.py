"""
Phase 3: Hypothesis Agent — uses Claude API to propose refined weighting schemes.

Round 1: Reads Phase 2 baseline evaluation results and proposes 1-3 new schemes.
Round 2+: Reads all prior results (including new scheme performance) and any
rejected proposals with reasons, then proposes refined schemes.

Each proposal includes:
  - name: short snake_case identifier
  - description: one-sentence explanation
  - code: valid Python (numpy only) defining compute_weights(n_levels)
  - basis: which specific result pattern motivated this proposal

The agent focuses on patterns in the data:
  - Which schemes dominate at which horizons?
  - Do learned weights resemble any heuristic?
  - Can top schemes be combined?
  - Are there parameter variations worth exploring?
"""

import json
import re
from typing import Dict, List, Optional


SYSTEM_PROMPT = """You are an expert in market microstructure analyzing OFI \
(Order Flow Imbalance) weighting scheme results from an expanding-window \
out-of-sample evaluation.

Your task: propose 1-3 refined or novel weighting schemes based on patterns \
in the evaluation results. Each scheme aggregates a 10-level OFI vector into \
a single scalar: weighted_OFI = sum(w_k * OFI_k) for k=1..n_levels.

CONSTRAINTS on proposed code:
- Must define: def compute_weights(n_levels): ... return w
- w must be a numpy 1D array of length n_levels
- All weights must be >= 0 and sum to 1.0
- Only numpy (as np) and math are available
- For data-dependent schemes, use optional kwargs:
  def compute_weights(n_levels, ofi_train=None, returns_train=None, \
bid_sizes_train=None, ask_sizes_train=None):
  where ofi_train is shape (n_train, n_levels), returns_train is (n_train,), etc.

RESPOND WITH ONLY a JSON array of proposals. Each proposal has exactly these \
keys: "name", "description", "code", "basis". No markdown, no commentary \
outside the JSON array."""


def build_hypothesis_prompt(
    eval_results: Dict,
    round_num: int,
    rejected: Optional[List[Dict]] = None,
    prior_proposals: Optional[List[str]] = None,
) -> str:
    """
    Build the user-message prompt for the Hypothesis Agent.

    Parameters
    ----------
    eval_results : dict
        Merged evaluation results with oos_r2, rankings, weight_summaries.
    round_num : int
    rejected : list of dict, optional
        Previously rejected proposals with 'name' and 'reason' fields.
    prior_proposals : list of str, optional
        Names of schemes already proposed (to avoid duplicates).
    """
    sections = []

    sections.append(f"## Round {round_num} — Evaluation Results\n")

    # Rankings
    rankings = eval_results.get('rankings', {})
    if rankings:
        sections.append("### Rankings by OOS R² (Campbell-Thompson 2008)")
        for h_str in sorted(rankings.keys(), key=int):
            entries = rankings[h_str]
            lines = [f"  {i+1}. {e['scheme']} ({e['oos_r2']:+.8f})"
                     for i, e in enumerate(entries)]
            sections.append(f"\nh={h_str} min:\n" + "\n".join(lines))

    # Weight summaries for new schemes
    ws = eval_results.get('weight_summaries', {})
    if ws:
        sections.append("\n### Weight Vectors (most recent training window)")
        for scheme, weights in ws.items():
            w_str = ", ".join(f"{v:.4f}" for v in weights)
            sections.append(f"  {scheme}: [{w_str}]")

    # Full R² table
    oos = eval_results.get('oos_r2', {})
    if oos:
        sections.append("\n### Full OOS R² Table")
        horizons = sorted(set(
            int(h) for h_vals in oos.values() for h in h_vals
        ))
        header = f"{'Scheme':<30}" + "".join(f"{'h='+str(h):>14}" for h in horizons)
        sections.append(header)
        for scheme in sorted(oos.keys()):
            row = f"{scheme:<30}"
            for h in horizons:
                val = oos[scheme].get(str(h))
                if val is not None:
                    row += f"{val:>14.8f}"
                else:
                    row += f"{'N/A':>14}"
            sections.append(row)

    # Previously rejected proposals
    if rejected:
        sections.append("\n### Previously Rejected Proposals")
        sections.append("Fix these issues if you want to re-propose:")
        for r in rejected:
            sections.append(f"  - {r.get('name', '?')}: {r.get('reason', '?')}")

    # Previously proposed scheme names (to avoid duplicates)
    if prior_proposals:
        sections.append(f"\n### Already Proposed Schemes (do not duplicate)")
        sections.append(f"  {', '.join(prior_proposals)}")

    sections.append("\n## Task")
    sections.append(
        "Based on the patterns in these results, propose 1-3 refined or novel "
        "weighting schemes. Focus on:\n"
        "- Variations on top-performing schemes (steeper/shallower decay)\n"
        "- Combinations of top performers (ensemble/hybrid)\n"
        "- Functional forms suggested by the weight vectors\n"
        "- Schemes that might capture patterns missed by the current best\n\n"
        "Respond with ONLY a JSON array of proposals."
    )

    return "\n".join(sections)


def parse_proposals(response_text: str) -> List[Dict]:
    """
    Parse Claude's response into a list of proposal dicts.

    Handles both clean JSON and JSON embedded in markdown code blocks.
    """
    text = response_text.strip()

    # Strip markdown code block if present
    md_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if md_match:
        text = md_match.group(1).strip()

    # Find the JSON array
    bracket_start = text.find('[')
    bracket_end = text.rfind(']')
    if bracket_start == -1 or bracket_end == -1:
        raise ValueError(f"No JSON array found in response: {text[:200]}...")

    json_str = text[bracket_start:bracket_end + 1]

    try:
        proposals = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in response: {e}")

    if not isinstance(proposals, list):
        raise ValueError(f"Expected JSON array, got {type(proposals).__name__}")

    required_keys = {'name', 'description', 'code', 'basis'}
    validated = []
    for i, p in enumerate(proposals):
        if not isinstance(p, dict):
            raise ValueError(f"Proposal {i} is not a dict")
        missing = required_keys - set(p.keys())
        if missing:
            raise ValueError(f"Proposal {i} ('{p.get('name', '?')}') missing keys: {missing}")
        validated.append({
            'name': str(p['name']),
            'description': str(p['description']),
            'code': str(p['code']),
            'basis': str(p['basis']),
        })

    return validated


def call_hypothesis_agent(
    eval_results: Dict,
    round_num: int,
    rejected: Optional[List[Dict]] = None,
    prior_proposals: Optional[List[str]] = None,
    model: str = "claude-sonnet-4-6",
    max_tokens: int = 4096,
) -> List[Dict]:
    """
    Call the Claude API to generate scheme proposals.

    Requires ANTHROPIC_API_KEY environment variable.

    Returns list of proposal dicts with keys: name, description, code, basis.
    """
    import anthropic

    client = anthropic.Anthropic()

    user_prompt = build_hypothesis_prompt(
        eval_results, round_num, rejected, prior_proposals,
    )

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    response_text = response.content[0].text
    return parse_proposals(response_text)
