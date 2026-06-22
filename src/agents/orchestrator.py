from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy

import numpy as np
import pandas as pd

from ..config import N_LEVELS, SIGNAL_IDX
from ..data.split import DataSplit
from ..schemes import get_all_schemes
from ..schemes.base import WeightingScheme
from ..eval.approach_a import ApproachAResult, evaluate_approach_a

from .hypothesis_agent import (
    build_hypothesis_prompt,
    call_hypothesis_agent,
    parse_proposals,
    DRY_RUN_PROPOSALS,
)
from .code_validator import validate_proposals
from .data_agent import evaluate_custom_schemes, merge_results
from ..eval.stratification import tag_strata, stratified_oos_r2
from ..eval.expanding_window import expanding_window_predictions
from ..eval.metrics import campbell_thompson_oos_r2
from ..eval.approach_a import _expanding_hist_mean


@dataclass
class RoundResult:
    round_num: int
    proposals: list[dict] = field(default_factory=list)
    accepted: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    results: list[ApproachAResult] = field(default_factory=list)
    custom_schemes: dict[str, WeightingScheme] = field(default_factory=dict)
    rankings: pd.DataFrame = field(default_factory=pd.DataFrame)
    top_scheme: str = ""


def _build_rankings(results: list[ApproachAResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "scheme": r.scheme_name,
            "oos_r2_trade": r.oos_r2_per_type.get("trade", np.nan),
            "oos_r2_cancel": r.oos_r2_per_type.get("cancel", np.nan),
            "oos_r2_submit": r.oos_r2_per_type.get("submit", np.nan),
            "oos_r2_combined": r.oos_r2_combined,
        })
    df = pd.DataFrame(rows).sort_values("oos_r2_combined", ascending=False)
    return df.reset_index(drop=True)


def _get_training_data(split: DataSplit) -> dict:
    """Extract training OFI and returns for validator sandbox."""
    train = split.train
    valid = ~np.isnan(train.contemp_returns)
    z_trade = train.z_ofi[valid, SIGNAL_IDX["trade"], :]
    returns = train.contemp_returns[valid]
    bid = train.avg_bid_sizes[valid]
    ask = train.avg_ask_sizes[valid]
    return {
        "ofi_train": z_trade,
        "returns_train": returns,
        "bid_sizes_train": bid,
        "ask_sizes_train": ask,
    }


def check_convergence(round_results: list[RoundResult], n_stable: int = 2) -> bool:
    """Top-ranked scheme stable for n_stable consecutive rounds."""
    if len(round_results) < n_stable:
        return False
    tops = [rr.top_scheme for rr in round_results[-n_stable:]]
    return len(set(tops)) == 1 and tops[0] != ""


def freeze_and_evaluate_test(
    split: DataSplit,
    best_scheme: WeightingScheme,
    return_type: str = "contemp",
) -> ApproachAResult:
    """Lock the best scheme, evaluate exactly once on the test set."""
    return evaluate_approach_a(
        split, best_scheme, return_type=return_type, eval_segment="test"
    )


def _compute_stratified_feedback(
    split: DataSplit,
    results: list[ApproachAResult],
    all_schemes: list[WeightingScheme],
    verbose: bool,
) -> dict[str, pd.DataFrame]:
    """Compute stratified R² using expanding-window predictions for top results."""
    strata_df = tag_strata(split.val)
    feedback = {}

    for col in ["time_of_day", "liquidity_q", "volatility_q"]:
        rows = []
        for r in results[:3]:
            scheme_obj = _find_scheme_by_name_from_list(r.scheme_name, all_schemes)
            if scheme_obj is None:
                stratum_r2 = stratified_oos_r2(r, strata_df, col)
            else:
                actuals, preds = expanding_window_predictions(
                    split, scheme_obj, return_type="contemp", refit_every_n_days=5)
                if len(actuals) > 0 and len(preds) > 0:
                    valid = ~np.isnan(preds) & ~np.isnan(actuals)
                    hist_means = _expanding_hist_mean(
                        split.train.contemp_returns[~np.isnan(split.train.contemp_returns)],
                        actuals)
                    ew_result = ApproachAResult(
                        scheme_name=r.scheme_name,
                        weights_trade=r.weights_trade,
                        weights_cancel=r.weights_cancel,
                        weights_submit=r.weights_submit,
                        beta=r.beta,
                        oos_r2_combined=campbell_thompson_oos_r2(
                            actuals[valid], preds[valid], hist_means[valid]),
                        oos_r2_per_type=r.oos_r2_per_type,
                        n_obs_train=r.n_obs_train,
                        n_obs_eval=int(np.sum(valid)),
                        actuals=actuals,
                        predictions=preds,
                        historical_means=hist_means,
                    )
                    stratum_r2 = stratified_oos_r2(ew_result, strata_df, col)
                else:
                    stratum_r2 = stratified_oos_r2(r, strata_df, col)
            row = {"scheme": r.scheme_name}
            row.update(stratum_r2)
            rows.append(row)
        feedback[col] = pd.DataFrame(rows)
    return feedback


def _find_scheme_by_name_from_list(
    name: str,
    schemes: list[WeightingScheme],
) -> WeightingScheme | None:
    """Find a scheme by name in a list of scheme instances."""
    for s in schemes:
        if s.name == name:
            return deepcopy(s)
    return None


def _format_stratified_patterns(
    strat_feedback: dict[str, pd.DataFrame],
) -> str:
    """Format stratified R² patterns as text for the hypothesis prompt."""
    parts = ["Stratified OOS R² patterns (top schemes):"]
    for col, df in strat_feedback.items():
        if df.empty:
            continue
        parts.append(f"\n  {col}:")
        for _, row in df.iterrows():
            vals = {k: v for k, v in row.items() if k != "scheme" and not pd.isna(v)}
            if vals:
                val_str = ", ".join(f"{k}: {v:.4f}" for k, v in vals.items())
                parts.append(f"    {row['scheme']} — {val_str}")
    return "\n".join(parts)


def run_orchestrator(
    split: DataSplit,
    max_rounds: int = 5,
    dry_run: bool = False,
    model: str = "claude-sonnet-4-6",
    output_dir: str | None = None,
    verbose: bool = True,
    return_type: str = "contemp",
) -> dict:
    """
    Main agentic loop.

    Round 1: evaluate standard scheme menu via Approach A.
    Subsequent rounds: call hypothesis agent, validate, evaluate, check convergence.
    """
    all_results: list[ApproachAResult] = []
    round_results: list[RoundResult] = []
    all_rejected: list[dict] = []
    converged = False

    for round_num in range(1, max_rounds + 1):
        if verbose:
            print(f"\n{'='*60}")
            print(f"  Round {round_num}/{max_rounds}")
            print(f"{'='*60}")

        rr = RoundResult(round_num=round_num)

        if round_num == 1:
            # Evaluate the standard scheme menu
            schemes = get_all_schemes()
            if verbose:
                print(f"  Evaluating {len(schemes)} standard schemes...")

            for scheme in schemes:
                try:
                    result = evaluate_approach_a(
                        split, scheme, return_type=return_type
                    )
                    rr.results.append(result)
                    if verbose:
                        print(
                            f"    {scheme.name:<30} "
                            f"combined R²={result.oos_r2_combined:>8.4f}"
                        )
                except (ValueError, np.linalg.LinAlgError, NotImplementedError) as e:
                    if verbose:
                        print(f"    {scheme.name:<30} FAILED: {e}")
                    continue

            all_results = merge_results(all_results, rr.results)
        else:
            # Hypothesis -> Validate -> Evaluate cycle
            # Compute stratified feedback (Agent 4)
            strat_text = None
            all_scheme_objs = list(get_all_schemes())
            for rr_prev in round_results:
                for cs in rr_prev.custom_schemes.values():
                    all_scheme_objs.append(cs)
            if all_results:
                try:
                    strat_feedback = _compute_stratified_feedback(
                        split, all_results[:3], all_scheme_objs, verbose)
                    strat_text = _format_stratified_patterns(strat_feedback)
                    if verbose and strat_text:
                        print(f"  Agent 4 (stratified feedback):")
                        for line in strat_text.split("\n")[:6]:
                            print(f"    {line}")
                except Exception:
                    pass

            if dry_run:
                proposals = DRY_RUN_PROPOSALS
                if verbose:
                    print(f"  Dry-run: using {len(proposals)} hardcoded proposals")
            else:
                if verbose:
                    print("  Calling hypothesis agent...")
                prompt = build_hypothesis_prompt(
                    round_results, round_num, rejected=all_rejected,
                    stratified_patterns=strat_text,
                )
                response = call_hypothesis_agent(prompt, model=model)
                proposals = parse_proposals(response)
                if verbose:
                    print(f"  Received {len(proposals)} proposals")

            rr.proposals = proposals

            # Validate
            train_data = _get_training_data(split)
            accepted, rejected = validate_proposals(
                proposals, n_levels=N_LEVELS, **train_data
            )
            rr.accepted = [p["name"] for p in accepted]
            rr.rejected = rejected
            all_rejected.extend(rejected)

            if verbose:
                print(f"  Accepted: {len(accepted)}, Rejected: {len(rejected)}")
                for rej in rejected:
                    print(f"    REJECTED {rej.get('name')}: {rej.get('rejection_reason')}")

            # Evaluate accepted proposals
            new_results, new_schemes = evaluate_custom_schemes(
                split, accepted, return_type=return_type
            )
            rr.results = new_results
            rr.custom_schemes = new_schemes

            if verbose:
                for res in new_results:
                    print(
                        f"    {res.scheme_name:<30} "
                        f"combined R²={res.oos_r2_combined:>8.4f}"
                    )

            all_results = merge_results(all_results, new_results)

        # Build rankings
        rr.rankings = _build_rankings(all_results)
        if not rr.rankings.empty:
            rr.top_scheme = str(rr.rankings.iloc[0]["scheme"])

        round_results.append(rr)

        if verbose and not rr.rankings.empty:
            print(f"\n  Top 5 after round {round_num}:")
            print(rr.rankings.head(5).to_string(index=False))

        # Check convergence
        if check_convergence(round_results):
            converged = True
            if verbose:
                print(f"\n  Converged: '{rr.top_scheme}' stable for 2 rounds.")
            break

    final_rankings = round_results[-1].rankings if round_results else pd.DataFrame()

    # Test-set evaluation
    test_result = None
    if converged and not final_rankings.empty:
        best_name = str(final_rankings.iloc[0]["scheme"])
        best_result = next(
            (r for r in all_results if r.scheme_name == best_name), None
        )
        if best_result is not None:
            # Rebuild the scheme for test evaluation
            best_scheme_obj = _find_scheme_by_name(best_name, round_results)
            if best_scheme_obj is not None:
                if verbose:
                    print(f"\n  Evaluating '{best_name}' on locked test set...")
                test_result = freeze_and_evaluate_test(
                    split, best_scheme_obj, return_type=return_type
                )
                if verbose:
                    print(f"  Test OOS R² = {test_result.oos_r2_combined:.4f}")

    return {
        "rounds": round_results,
        "final_rankings": final_rankings,
        "converged": converged,
        "test_result": test_result,
    }


def _find_scheme_by_name(
    name: str,
    round_results: list[RoundResult],
) -> WeightingScheme | None:
    """Find a scheme by name — checks registry first, then stored custom schemes."""
    from ..schemes.base import SCHEME_REGISTRY

    if name in SCHEME_REGISTRY:
        return SCHEME_REGISTRY[name]()

    for rr in reversed(round_results):
        if name in rr.custom_schemes:
            return rr.custom_schemes[name]

    return None
