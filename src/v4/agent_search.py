"""LLM-driven agentic search over the v4 weighting-family product.

The v4 candidate space is the family product ``{equal, exponential, pca, pls,
ridge}`` chosen independently for the cancel and submit channels (trade is fixed
to level 1). This module makes the ``agent`` search method a genuine
LLM-in-the-loop searcher over *that same family product*: a hypothesis agent
proposes ``(cancel, submit)`` family pairs given the current validation ranking,
each proposal is checked for admissibility by :func:`core.validate_scheme_pair`,
scored on validation by the caller-supplied ``evaluator``, and the leader is
refined over a second round before the candidate budget is filled.

It is a drop-in replacement for the deterministic ``_agent_candidates`` heuristic
in :mod:`src.v4.experiment` and returns the identical
``(list[FittedCandidate], list[dict])`` contract, so the rest of the locked-test
pipeline (freeze, threshold calibration, single test access, post-freeze
inference) is unchanged.

The module imports only from :mod:`src.v4.core` and
:mod:`src.agents.hypothesis_agent`; it never imports from
:mod:`src.v4.experiment`, so there is no import cycle.
"""

from __future__ import annotations

import json
import re

from .core import CANDIDATE_BUDGET, FAMILIES, SIGNED_FAMILIES, SchemePair, validate_scheme_pair

# Families the LLM may choose from, as a closed set. Proposals naming anything
# outside this set are rejected at parse time, so no code sandbox is required
# (unlike the legacy free-form ``compute_weights`` agent).
_FAMILY_SET = frozenset(FAMILIES)

V4_AGENT_SYSTEM_PROMPT = """\
You are an expert in market-microstructure / order-flow-imbalance (OFI) research
acting as the hypothesis agent in an automated weighting-scheme search.

The pipeline decomposes OFI into three event channels (trade, cancel, submit) at
K = 10 price levels. Trade is FIXED to level 1 and is not searchable. For the
cancel and submit channels you must choose a depth-weighting family from EXACTLY
this closed set (a degrees-of-freedom ladder):

  - equal        : w_k = 1/10 (0 parameters; uniform across depth)
  - exponential  : w_k proportional to exp(-lambda*(k-1)) (1 parameter; top-of-book)
  - pca          : top principal component of the level covariance (unsupervised)
  - pls           : one-component partial least squares (supervised, return-covariant)
  - ridge        : L2-shrunk regression coefficients (shrinkage)

A candidate is the pair (cancel_family, submit_family). Propose pairs that are
economically motivated by the validation feedback you are given, trading
flexibility against overfitting on a small sample.

Return ONLY a JSON array of 1-5 objects, each with keys:
  "cancel" (one of the five family names),
  "submit" (one of the five family names),
  "basis"  (one short sentence of economic rationale).
No prose outside the JSON array.
"""


def _interpretability(candidate: SchemePair) -> dict:
    return {
        signal: (
            "unrestricted_signed"
            if family in SIGNED_FAMILIES
            else "interpretable_non_negative"
        )
        for signal, family in candidate.as_dict().items()
    }


def _evaluate_one(
    candidate: SchemePair,
    round_number: int,
    reason: str,
    source: str,
    seen: set[str],
    evaluator,
    results: list,
    ledger: list[dict],
) -> None:
    """Validate, score, and ledger a single proposed family pair.

    Mirrors the ledger schema of ``experiment._validate_and_evaluate`` so the
    agent ledger merges cleanly with the other search methods, but records the
    LLM's economic rationale in ``reason_proposed`` and the proposal provenance
    (LLM round vs. deterministic fallback fill) in ``source_family`` so a reader
    can tell, after the fact, whether the slate was genuinely agent-driven.
    """
    entry = {
        "method": "agent",
        "round": round_number,
        "source_family": source,
        "reason_proposed": reason,
        **candidate.as_dict(),
        "candidate_key": candidate.key,
        "triplet": candidate.key,
        "interpretability": _interpretability(candidate),
    }
    valid, validity_reason = validate_scheme_pair(candidate, seen)
    if not valid:
        ledger.append({**entry, "validation_status": "rejected", "rejection_reason": validity_reason})
        return
    seen.add(candidate.key)
    try:
        result = evaluator(candidate)
    except Exception as error:  # noqa: BLE001 - record the failure, keep searching
        ledger.append({**entry, "validation_status": "rejected", "rejection_reason": str(error)})
        return
    results.append(result)
    ledger.append({
        **entry,
        "validation_status": "evaluated",
        "rejection_reason": "",
        "validation_r2": result.validation_r2,
        "final_rank": float("nan"),
    })


def _ranking_text(standard_results: list, top_results: list | None = None) -> str:
    """Render the current validation ranking as compact feedback for the agent."""
    lines = ["Current validation OOS R^2 by (cancel|submit) family pair:"]
    pool = list(standard_results) + list(top_results or [])
    seen_keys: set[str] = set()
    ranked = sorted(pool, key=lambda r: r.validation_r2, reverse=True)
    for r in ranked:
        if r.triplet.key in seen_keys:
            continue
        seen_keys.add(r.triplet.key)
        lines.append(
            f"  cancel={r.triplet.cancel:<12} submit={r.triplet.submit:<12} "
            f"val_r2={r.validation_r2:+.5f}"
        )
    return "\n".join(lines)


def _parse_family_pairs(response: str) -> list[tuple[str, str, str]]:
    """Extract validated (cancel, submit, basis) triples from an LLM response."""
    fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", response, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        bracket = re.search(r"\[.*\]", response, re.DOTALL)
        if not bracket:
            return []
        text = bracket.group(0)
    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([\]}])", r"\1", text)
        try:
            items = json.loads(cleaned)
        except json.JSONDecodeError:
            return []
    if not isinstance(items, list):
        return []
    pairs = []
    for item in items:
        if not isinstance(item, dict):
            continue
        cancel = str(item.get("cancel", "")).strip().lower()
        submit = str(item.get("submit", "")).strip().lower()
        if cancel in _FAMILY_SET and submit in _FAMILY_SET:
            basis = str(item.get("basis", "")).strip()[:240] or "agent proposal"
            pairs.append((cancel, submit, basis))
    return pairs


def _dry_run_pairs(best_family: str) -> list[tuple[str, str, str]]:
    """Deterministic offline proposals (no API) that exercise this code path."""
    raw = [
        (best_family, "ridge", "shrink submit depth while keeping the leading cancel family"),
        ("ridge", best_family, "mirror: shrink cancel depth, keep the leading submit family"),
        ("pls", "ridge", "supervised cancel direction with shrunk submit depth"),
        ("ridge", "pls", "shrunk cancel depth with supervised submit direction"),
        ("exponential", "ridge", "top-of-book cancel concentration with shrunk submit"),
        ("equal", best_family, "uniform-cancel control against the leading submit family"),
    ]
    out, seen = [], set()
    for cancel, submit, basis in raw:
        if cancel in _FAMILY_SET and submit in _FAMILY_SET and (cancel, submit) not in seen:
            seen.add((cancel, submit))
            out.append((cancel, submit, basis))
    return out


def _propose(
    standard_results: list,
    top_results: list,
    round_number: int,
    model: str,
    dry_run: bool,
    best_family: str,
) -> list[tuple[str, str, str]]:
    if dry_run:
        return _dry_run_pairs(best_family)
    # Imported lazily so the module (and the dry-run/offline path) does not
    # require the anthropic package to be importable.
    from ..agents.hypothesis_agent import call_hypothesis_agent

    prompt = (
        f"Round {round_number} of the agentic family-pair search.\n\n"
        f"{_ranking_text(standard_results, top_results)}\n\n"
        "Propose 1-5 new (cancel, submit) family pairs to evaluate next. "
        "Prefer pairs not already listed above. Return ONLY the JSON array."
    )
    try:
        response = call_hypothesis_agent(prompt, model=model, system=V4_AGENT_SYSTEM_PROMPT)
    except Exception:  # noqa: BLE001 - any API/parse failure degrades to the fallback fill
        return []
    return _parse_family_pairs(response)


def agent_candidates_llm(
    standard_results: list,
    evaluator,
    *,
    seed: int = 0,
    model: str = "claude-sonnet-4-6",
    dry_run: bool = False,
) -> tuple[list, list[dict]]:
    """Run the LLM family-pair agent and return ``(results, ledger)``.

    Drop-in replacement for ``experiment._agent_candidates``. ``standard_results``
    is the already-scored standard menu (best first); ``evaluator(candidate)``
    returns a ``FittedCandidate`` scored on validation. The candidate budget is
    always filled — first from accepted LLM proposals, then a deterministic
    family-product fallback — so the locked-test stage has a complete agent slate.
    """
    if not standard_results:
        raise RuntimeError("agent: no successful standard-menu fits available")
    best_family = standard_results[0].triplet.cancel

    results: list = []
    ledger: list[dict] = []
    seen: set[str] = set()

    # Round 1 — propose from the standard-menu ranking.
    round1_source = "agent_dry_run" if dry_run else "agent_llm_round1"
    for cancel, submit, basis in _propose(standard_results, [], 1, model, dry_run, best_family):
        if len(results) >= CANDIDATE_BUDGET:
            break
        _evaluate_one(SchemePair(cancel, submit), 1, basis, round1_source, seen, evaluator, results, ledger)

    # Round 2 — refine around the current leader using the agent's own feedback.
    if results and len(results) < CANDIDATE_BUDGET:
        round2_source = "agent_dry_run" if dry_run else "agent_llm_round2"
        for cancel, submit, basis in _propose(standard_results, results, 2, model, dry_run, best_family):
            if len(results) >= CANDIDATE_BUDGET:
                break
            _evaluate_one(SchemePair(cancel, submit), 2, basis, round2_source, seen, evaluator, results, ledger)

    # Integrity guard: in a real (non-dry-run) LLM run, refuse to fill the whole
    # slate from the deterministic fallback and still label it "agent". If the
    # API key is missing, the model is unreachable, or every response was
    # unparseable, ``_propose`` returns nothing and we would otherwise silently
    # reproduce a deterministic family-product slate under the "agent" name.
    # Fail loudly so a rerun cannot misreport heuristic results as agentic.
    proposals_evaluated = len(results)
    if not dry_run and proposals_evaluated == 0:
        raise RuntimeError(
            "agent_mode='llm' produced zero usable LLM proposals across both "
            "rounds; every candidate would come from the deterministic fallback "
            "fill. Refusing to report a fully deterministic slate as 'agent'. "
            "Check ANTHROPIC_API_KEY and model access, or use --agent-mode heuristic."
        )

    # Deterministic fallback fill (family product) so the budget is always met.
    fallback = ((a, b) for a in FAMILIES for b in FAMILIES)
    while len(results) < CANDIDATE_BUDGET:
        try:
            cancel, submit = next(fallback)
        except StopIteration as exc:
            raise RuntimeError("agent: family-product fallback could not fill the budget") from exc
        _evaluate_one(
            SchemePair(cancel, submit), 2, "budget-fill fallback", "agent_fallback_fill",
            seen, evaluator, results, ledger,
        )
    return results, ledger
