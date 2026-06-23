from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .agent_search import agent_candidates_llm
from .core import (
    CANDIDATE_BUDGET,
    DAILY_CONTEMP_TARGETS,
    DAILY_TARGETS,
    FAMILIES,
    PRIMARY_TARGET,
    SIGNALS,
    SHORT_HORIZON_TARGETS,
    TARGETS,
    DailyPanel,
    SchemePair,
    TestVault,
    build_signals,
    fit_second_stage,
    fit_scheme_pair,
    oos_r2,
    predict_second_stage,
    score_by_ticker,
    validate_scheme_pair,
)
from .data import (
    BUCKETS,
    INTRADAY_TARGET_BUCKETS,
    INTRADAY_TARGET_SPECS,
    SPLIT_BASIS,
    SPLIT_POLICY,
    SPLIT_RATIOS,
    build_or_load_panels,
    load_raw_trade_depth_audit,
)
from .inference import (
    block_bootstrap_metric_difference,
    block_bootstrap_oos_r2,
    block_bootstrap_pnl,
    build_prediction_table,
    diebold_mariano_pairwise,
    multiple_testing_fdr,
    one_se_loss_band,
)
from .pnl import (
    EXECUTION_MODEL,
    FILL_ASSUMPTION,
    QUEUE_ASSUMPTION,
    calibrate_thresholds,
    cost_sensitivity,
    evaluate_pnl,
    pnl_contributions,
)


@dataclass(frozen=True)
class V4Config:
    data_dirs: dict[str, str]
    output_dir: str = "results/v4"
    cache_dir: str = "results/v4/cache"
    seed: int = 20260612
    rebuild_cache: bool = False
    # Search behaviour for the "agent" method. "llm" routes candidate proposal
    # through the genuine LLM family-pair agent in src/v4/agent_search.py;
    # "heuristic" keeps the deterministic _agent_candidates fallback (default, so
    # offline runs and tests need no API key). agent_dry_run exercises the llm
    # path with fixed offline proposals (no Anthropic call).
    agent_mode: str = "heuristic"
    agent_model: str = "claude-sonnet-4-6"
    agent_dry_run: bool = False
    buckets: tuple[str, ...] | None = None
    skip_contemp: bool = False
    bootstrap_reps: int = 200


@dataclass
class FittedCandidate:
    method: str
    triplet: SchemePair
    weights: dict[str, np.ndarray]
    weight_metadata: dict[str, dict]
    beta: np.ndarray
    columns: list[str]
    validation_r2: float
    validation_by_ticker: dict[str, float]
    signal_only_r2: dict[str, float]
    signal_only_models: dict[str, tuple[np.ndarray, list[str]]]
    validation_model_ticker_r2: dict[str, dict[str, float]]
    validation_predictions: np.ndarray

    @property
    def frozen_id(self) -> str:
        return f"{self.method}:{self.triplet.key}"


def _train_means(train: DailyPanel, target: str) -> tuple[float, dict[str, float]]:
    pooled = float(train.frame[target].mean())
    by_ticker = train.frame.groupby("ticker")[target].mean().astype(float).to_dict()
    return pooled, by_ticker


def evaluate_candidate(
    method: str,
    triplet: SchemePair,
    train: DailyPanel,
    validation: DailyPanel,
    target: str,
    seed: int,
) -> FittedCandidate:
    weights, metadata = fit_scheme_pair(triplet, train, target, seed)
    train_signals = build_signals(train, weights)
    val_signals = build_signals(validation, weights)
    beta, columns = fit_second_stage(train, target, train_signals)
    predictions = predict_second_stage(validation, val_signals, beta, columns)
    pooled_mean, ticker_means = _train_means(train, target)
    benchmark = validation.frame["ticker"].map(ticker_means).to_numpy(dtype=float)
    combined_r2 = oos_r2(
        validation.frame[target].to_numpy(dtype=float), predictions, benchmark
    )
    signal_only = {}
    signal_only_models = {}
    validation_model_ticker_r2 = {
        "combined": score_by_ticker(validation, target, predictions, ticker_means)
    }
    for signal in SIGNALS:
        single_beta, single_columns = fit_second_stage(
            train, target, train_signals, included=(signal,)
        )
        single_prediction = predict_second_stage(
            validation, val_signals, single_beta, single_columns
        )
        signal_only[signal] = oos_r2(
            validation.frame[target].to_numpy(dtype=float),
            single_prediction,
            benchmark,
        )
        signal_only_models[signal] = (single_beta, single_columns)
        validation_model_ticker_r2[signal] = score_by_ticker(
            validation, target, single_prediction, ticker_means
        )
    return FittedCandidate(
        method=method,
        triplet=triplet,
        weights=weights,
        weight_metadata=metadata,
        beta=beta,
        columns=columns,
        validation_r2=combined_r2,
        validation_by_ticker=score_by_ticker(
            validation, target, predictions, ticker_means
        ),
        signal_only_r2=signal_only,
        signal_only_models=signal_only_models,
        validation_model_ticker_r2=validation_model_ticker_r2,
        validation_predictions=predictions,
    )


def _standard_candidates() -> list[SchemePair]:
    return [
        SchemePair("equal", "equal"),
        SchemePair("exponential", "exponential"),
        SchemePair("pca", "pca"),
        SchemePair("pls", "pls"),
        SchemePair("ridge", "ridge"),
        SchemePair("equal", "exponential"),
        SchemePair("exponential", "equal"),
        SchemePair("pca", "ridge"),
        SchemePair("ridge", "pca"),
        SchemePair("pls", "ridge"),
    ]


def _grid_candidates() -> list[SchemePair]:
    return [
        SchemePair("equal", "equal"),
        SchemePair("exponential", "exponential"),
        SchemePair("pca", "pca"),
        SchemePair("pls", "pls"),
        SchemePair("ridge", "ridge"),
        SchemePair("exponential", "ridge"),
        SchemePair("ridge", "exponential"),
        SchemePair("pls", "ridge"),
        SchemePair("pca", "pls"),
        SchemePair("ridge", "pca"),
    ]


def _random_candidates(seed: int) -> list[SchemePair]:
    rng = np.random.default_rng(seed)
    candidates = []
    seen = set()
    while len(candidates) < CANDIDATE_BUDGET:
        values = rng.choice(FAMILIES, size=2, replace=True)
        candidate = SchemePair(*map(str, values))
        if candidate.key not in seen:
            candidates.append(candidate)
            seen.add(candidate.key)
    return candidates


def _agent_candidates(
    standard_results: list[FittedCandidate],
    evaluator,
) -> tuple[list[FittedCandidate], list[dict]]:
    if not standard_results:
        raise RuntimeError("agent: no successful round-one fits available")
    best_family = standard_results[0].triplet.cancel
    round_one = [
        SchemePair(best_family, "ridge"),
        SchemePair("ridge", best_family),
        SchemePair("pls", "ridge"),
        SchemePair("ridge", "pls"),
        SchemePair("exponential", "ridge"),
    ]
    results = []
    ledger = []
    seen = set()
    for candidate in round_one:
        _validate_and_evaluate("agent", 1, candidate, seen, evaluator, results, ledger)

    if not results:
        raise RuntimeError("agent: zero successful round-one fits; cannot propose round two")
    top = max(results, key=lambda result: result.validation_r2).triplet
    alternatives = [family for family in FAMILIES if family != best_family]
    round_two = [
        SchemePair(top.cancel, family) for family in alternatives[:2]
    ] + [
        SchemePair(family, top.submit) for family in alternatives[:2]
    ] + [
        SchemePair("equal", top.submit),
        SchemePair("ridge", top.submit),
        SchemePair("pls", top.submit),
    ]
    for candidate in round_two:
        if len(results) >= CANDIDATE_BUDGET:
            break
        _validate_and_evaluate("agent", 2, candidate, seen, evaluator, results, ledger)

    fallback = (
        SchemePair(a, b) for a in FAMILIES for b in FAMILIES
    )
    while len(results) < CANDIDATE_BUDGET:
        try:
            candidate = next(fallback)
        except StopIteration as exc:
            raise RuntimeError("agent: valid evaluation budget could not be filled") from exc
        _validate_and_evaluate("agent", 2, candidate, seen, evaluator, results, ledger)
    return results, ledger


def _validate_and_evaluate(
    method: str,
    round_number: int,
    candidate: SchemePair,
    seen: set[str],
    evaluator,
    results: list[FittedCandidate],
    ledger: list[dict],
) -> None:
    valid, reason = validate_scheme_pair(candidate, seen)
    entry = {
        "method": method,
        "round": round_number,
        "source_family": "fixed_grid" if method != "agent" else "agent_proposal",
        "reason_proposed": "candidate budget proposal",
        **candidate.as_dict(),
        "candidate_key": candidate.key,
        "triplet": candidate.key,
        "interpretability": {
            signal: (
                "unrestricted_signed"
                if family in ("pca", "pls", "ridge")
                else "interpretable_non_negative"
            )
            for signal, family in candidate.as_dict().items()
        },
    }
    if not valid:
        ledger.append({**entry, "validation_status": "rejected", "rejection_reason": reason})
        return
    seen.add(candidate.key)
    try:
        result = evaluator(candidate)
    except Exception as error:
        ledger.append({**entry, "validation_status": "rejected", "rejection_reason": str(error)})
        return
    results.append(result)
    ledger.append({
        **entry,
        "validation_status": "evaluated",
        "rejection_reason": "",
        "validation_r2": result.validation_r2,
        "final_rank": np.nan,
    })


def _evaluate_budget(
    method: str,
    candidates: list[SchemePair],
    evaluator,
) -> tuple[list[FittedCandidate], list[dict]]:
    results = []
    ledger = []
    seen = set()
    for candidate in candidates:
        _validate_and_evaluate(
            method, 0, candidate, seen, evaluator, results, ledger
        )
    if len(results) != CANDIDATE_BUDGET or len(candidates) != CANDIDATE_BUDGET:
        raise RuntimeError(f"{method}: valid evaluation budget was not filled")
    return results, ledger


def _targets_for_panel(
    panel: DailyPanel, skip_contemp: bool = False,
) -> tuple[str, ...]:
    if panel.bucket_size in INTRADAY_TARGET_BUCKETS:
        spec = INTRADAY_TARGET_SPECS[panel.bucket_size]
        if skip_contemp:
            names = tuple(spec["forward"].keys())
        else:
            names = (spec["contemp"], *spec["forward"].keys())
        return tuple(name for name in names if name in panel.frame.columns)
    daily = DAILY_TARGETS + (() if skip_contemp else DAILY_CONTEMP_TARGETS)
    return tuple(target for target in daily if target in panel.frame.columns)


def _test_candidate(
    candidate: FittedCandidate,
    test: DailyPanel,
    train: DailyPanel,
    target: str,
) -> tuple[dict, np.ndarray, dict[str, dict[str, float]], np.ndarray]:
    signals = build_signals(test, candidate.weights)
    predictions = predict_second_stage(test, signals, candidate.beta, candidate.columns)
    pooled_mean, ticker_means = _train_means(train, target)
    benchmark = test.frame["ticker"].map(ticker_means).to_numpy(dtype=float)
    model_scores = {
        "combined": {
            "pooled": oos_r2(
                test.frame[target].to_numpy(dtype=float), predictions, benchmark
            ),
            **score_by_ticker(test, target, predictions, ticker_means),
        }
    }
    row = {
        "test_r2": oos_r2(
            test.frame[target].to_numpy(dtype=float), predictions, benchmark
        ),
        **{
            f"test_r2_{ticker}": score
            for ticker, score in score_by_ticker(
                test, target, predictions, ticker_means
            ).items()
        },
    }
    for signal, (beta, columns) in candidate.signal_only_models.items():
        signal_predictions = predict_second_stage(test, signals, beta, columns)
        row[f"test_r2_{signal}"] = oos_r2(
            test.frame[target].to_numpy(dtype=float),
            signal_predictions,
            benchmark,
        )
        model_scores[signal] = {
            "pooled": row[f"test_r2_{signal}"],
            **score_by_ticker(test, target, signal_predictions, ticker_means),
        }
    return row, predictions, model_scores, benchmark


def run_experiment(config: V4Config, verbose: bool = True) -> dict[str, pd.DataFrame]:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panels = build_or_load_panels(
        config.data_dirs, config.cache_dir, config.rebuild_cache, verbose,
        only_buckets=config.buckets,
    )
    if not panels:
        raise ValueError(
            f"No panels matched --buckets {config.buckets}; "
            f"available: {list(BUCKETS)}"
        )
    validation_rows = []
    test_rows = []
    weights_rows = []
    ledger_rows = []
    threshold_rows = []
    pnl_rows = []
    pnl_contribution_rows = []
    cost_rows = []
    r2_rows = []
    diagnostic_rows = []
    locked_prediction_rows = []
    vaults = {bucket: TestVault(panel) for bucket, panel in panels.items()}
    frozen_by_bucket: dict[str, list[str]] = {bucket: [] for bucket in BUCKETS}
    frozen: dict[tuple[str, str, str], FittedCandidate] = {}

    for bucket, panel in panels.items():
        train = panel.subset("train")
        validation = panel.subset("val")
        for target_index, target in enumerate(_targets_for_panel(panel, config.skip_contemp)):
            seed = config.seed + 100 * list(BUCKETS).index(bucket) + target_index
            evaluator = lambda triplet, s=seed: evaluate_candidate(
                "", triplet, train, validation, target, s
            )
            standard, standard_ledger = _evaluate_budget(
                "standard", _standard_candidates(), evaluator
            )
            standard.sort(key=lambda item: item.validation_r2, reverse=True)
            if config.agent_mode == "llm":
                agent, agent_ledger = agent_candidates_llm(
                    standard,
                    evaluator,
                    seed=seed,
                    model=config.agent_model,
                    dry_run=config.agent_dry_run,
                )
            else:
                agent, agent_ledger = _agent_candidates(standard, evaluator)
            grid, grid_ledger = _evaluate_budget(
                "grid", _grid_candidates(), evaluator
            )
            random_results, random_ledger = _evaluate_budget(
                "random", _random_candidates(seed), evaluator
            )
            method_results = {
                "standard": standard,
                "agent": agent,
                "grid": grid,
                "random": random_results,
            }
            for method, results in method_results.items():
                for rank, result in enumerate(
                    sorted(results, key=lambda item: item.validation_r2, reverse=True),
                    start=1,
                ):
                    result.method = method
                    validation_rows.append({
                        "bucket_size": bucket,
                        "target": target,
                        "method": method,
                        "rank": rank,
                        "triplet": result.triplet.key,
                        "candidate_budget": CANDIDATE_BUDGET,
                        "validation_r2_combined": result.validation_r2,
                        "validation_r2_trade": result.signal_only_r2["trade"],
                        "validation_r2_cancel": result.signal_only_r2["cancel"],
                        "validation_r2_submit": result.signal_only_r2["submit"],
                        **{
                            f"validation_r2_{ticker}": score
                            for ticker, score in result.validation_by_ticker.items()
                        },
                    })
                    for model_type in ("combined", *SIGNALS):
                        pooled_score = (
                            result.validation_r2
                            if model_type == "combined"
                            else result.signal_only_r2[model_type]
                        )
                        r2_rows.append({
                            "segment": "validation",
                            "bucket_size": bucket,
                            "target": target,
                            "method": method,
                            "rank": rank,
                            "triplet": result.triplet.key,
                            "model_type": model_type,
                            "ticker": "pooled",
                            "oos_r2": pooled_score,
                        })
                        for ticker, score in result.validation_model_ticker_r2[
                            model_type
                        ].items():
                            r2_rows.append({
                                "segment": "validation",
                                "bucket_size": bucket,
                                "target": target,
                                "method": method,
                                "rank": rank,
                                "triplet": result.triplet.key,
                                "model_type": model_type,
                                "ticker": ticker,
                                "oos_r2": score,
                            })
                    diagnostic_rows.extend(_validation_diagnostics(
                        validation, target, result.validation_predictions,
                        bucket, method, result.triplet.key, rank,
                    ))
                winner = max(results, key=lambda item: item.validation_r2)
                winner.method = method
                frozen[(bucket, target, method)] = winner
                frozen_by_bucket[bucket].append(
                    f"{bucket}:{target}:{winner.frozen_id}"
                )
                long_threshold, short_threshold, validation_net = calibrate_thresholds(
                    validation, target, winner.validation_predictions
                )
                threshold_rows.append({
                    "bucket_size": bucket,
                    "target": target,
                    "method": method,
                    "triplet": winner.triplet.key,
                    "long_threshold": long_threshold,
                    "short_threshold": short_threshold,
                    "validation_net_pnl": validation_net,
                })
                for signal in SIGNALS:
                    for level, weight in enumerate(winner.weights[signal], start=1):
                        weights_rows.append({
                            "bucket_size": bucket,
                            "target": target,
                            "method": method,
                            "triplet": winner.triplet.key,
                            "signal": signal,
                            "family": getattr(winner.triplet, signal),
                            "level": level,
                            "weight": weight,
                        })
                for column, coefficient in zip(winner.columns, winner.beta):
                    weights_rows.append({
                        "bucket_size": bucket,
                        "target": target,
                        "method": method,
                        "triplet": winner.triplet.key,
                        "signal": "second_stage",
                        "family": column,
                        "level": 0,
                        "weight": coefficient,
                    })
            ledger_rows.extend([
                {"bucket_size": bucket, "target": target, **row}
                for row in (
                    standard_ledger + agent_ledger + grid_ledger + random_ledger
                )
            ])

    frozen_timestamp = datetime.now(timezone.utc).isoformat()
    for bucket, vault in vaults.items():
        vault.freeze(frozen_by_bucket[bucket])

    threshold_lookup = {
        (row["bucket_size"], row["target"], row["method"]): row
        for row in threshold_rows
    }
    for bucket, panel in panels.items():
        train = panel.subset("train")
        test = vaults[bucket].open_test("single locked evaluation of frozen winners")
        for target in _targets_for_panel(panel, config.skip_contemp):
            for method in ("standard", "agent", "grid", "random"):
                winner = frozen[(bucket, target, method)]
                test_metrics, predictions, model_scores, benchmark = _test_candidate(
                    winner, test, train, target
                )
                locked_prediction_rows.extend(build_prediction_table(
                    test, target, bucket, method, winner.triplet.key,
                    predictions, benchmark
                ).to_dict("records"))
                test_rows.append({
                    "bucket_size": bucket,
                    "target": target,
                    "method": method,
                    "triplet": winner.triplet.key,
                    "validation_r2": winner.validation_r2,
                    "candidate_budget": CANDIDATE_BUDGET,
                    "interpretability": _triplet_interpretability(winner.triplet),
                    **test_metrics,
                })
                for model_type, ticker_scores in model_scores.items():
                    for ticker, score in ticker_scores.items():
                        r2_rows.append({
                            "segment": "locked_test",
                            "bucket_size": bucket,
                            "target": target,
                            "method": method,
                            "rank": 1,
                            "triplet": winner.triplet.key,
                            "model_type": model_type,
                            "ticker": ticker,
                            "oos_r2": score,
                        })
                threshold = threshold_lookup[(bucket, target, method)]
                baseline = evaluate_pnl(
                    test, target, predictions,
                    threshold["long_threshold"], threshold["short_threshold"],
                    1.0, 0.003, 0.0,
                )
                pnl_rows.append({
                    "bucket_size": bucket,
                    "target": target,
                    "method": method,
                    "triplet": winner.triplet.key,
                    **baseline,
                })
                contrib = pnl_contributions(
                    test, target, predictions,
                    threshold["long_threshold"], threshold["short_threshold"],
                    1.0, 0.003, 0.0,
                )
                contrib.insert(0, "triplet", winner.triplet.key)
                contrib.insert(0, "method", method)
                contrib.insert(0, "target", target)
                contrib.insert(0, "bucket_size", bucket)
                pnl_contribution_rows.extend(contrib.to_dict("records"))
                sensitivity = cost_sensitivity(
                    test, target, predictions,
                    threshold["long_threshold"], threshold["short_threshold"],
                )
                sensitivity.insert(0, "method", method)
                sensitivity.insert(0, "target", target)
                sensitivity.insert(0, "bucket_size", bucket)
                cost_rows.extend(sensitivity.to_dict("records"))

    validation_table = pd.DataFrame(validation_rows)
    ledger_table = pd.DataFrame(ledger_rows)
    if not validation_table.empty and not ledger_table.empty:
        rank_table = validation_table[[
            "bucket_size", "target", "method", "triplet", "rank"
        ]].rename(columns={"rank": "final_rank_resolved"})
        ledger_table = ledger_table.merge(
            rank_table,
            on=["bucket_size", "target", "method", "triplet"],
            how="left",
        )
        ledger_table["final_rank"] = ledger_table["final_rank_resolved"]
        ledger_table = ledger_table.drop(columns=["final_rank_resolved"])
    locked_predictions = pd.DataFrame(locked_prediction_rows)
    pnl_contributions_table = pd.DataFrame(pnl_contribution_rows)
    bootstrap_r2 = block_bootstrap_oos_r2(
        locked_predictions, seed=config.seed, n_boot=config.bootstrap_reps,
    ) if not locked_predictions.empty else pd.DataFrame()
    bootstrap_differences = block_bootstrap_metric_difference(
        locked_predictions, seed=config.seed + 1, n_boot=config.bootstrap_reps,
    ) if not locked_predictions.empty else pd.DataFrame()
    dm_table = diebold_mariano_pairwise(
        locked_predictions
    ) if not locked_predictions.empty else pd.DataFrame()
    loss_band_table = one_se_loss_band(
        locked_predictions
    ) if not locked_predictions.empty else pd.DataFrame()
    bootstrap_pnl = block_bootstrap_pnl(
        pnl_contributions_table, seed=config.seed + 2, n_boot=config.bootstrap_reps,
    ) if not pnl_contributions_table.empty else pd.DataFrame()
    fdr_table = multiple_testing_fdr(dm_table) if not dm_table.empty else pd.DataFrame()

    tables = {
        "validation_results": validation_table,
        "locked_test_results": pd.DataFrame(test_rows),
        "locked_test_predictions": locked_predictions,
        "frozen_weights_coefficients": pd.DataFrame(weights_rows),
        "agent_ledger": ledger_table,
        "thresholds": pd.DataFrame(threshold_rows),
        "pnl_results": pd.DataFrame(pnl_rows),
        "pnl_contributions": pnl_contributions_table,
        "cost_sensitivity": pd.DataFrame(cost_rows),
        "r2_results_long": pd.DataFrame(r2_rows),
        "validation_diagnostics": pd.DataFrame(diagnostic_rows),
        "bootstrap_oos_r2": bootstrap_r2,
        "bootstrap_metric_differences": bootstrap_differences,
        "bootstrap_pnl": bootstrap_pnl,
        "diebold_mariano_pairwise": dm_table,
        "one_se_loss_band": loss_band_table,
        "multiple_testing_fdr": fdr_table,
        "standardized_trade_depth_diagnostics": _standardized_trade_depth_diagnostics(panels),
        "trade_depth_raw_audit": load_raw_trade_depth_audit(config.cache_dir),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)

    _write_manifest(
        output, config, panels, tables, vaults, frozen_timestamp
    )
    _make_figures(output, tables)
    _write_disclosure(output)
    _write_summary(output, tables)
    return tables


def _validation_diagnostics(
    panel: DailyPanel,
    target: str,
    predictions: np.ndarray,
    bucket: str,
    method: str,
    triplet: str,
    rank: int,
) -> list[dict]:
    actual = panel.frame[target].to_numpy(dtype=float)
    residual = actual - predictions
    spread = panel.frame["entry_spread"].to_numpy(dtype=float)
    volatility = np.abs(actual)
    rows = []
    regimes = {
        "all": np.full(len(actual), "all", dtype=object),
        "liquidity": pd.qcut(spread, 4, labels=False, duplicates="drop"),
        "volatility": pd.qcut(volatility, 4, labels=False, duplicates="drop"),
    }
    for regime_type, labels in regimes.items():
        labels = np.asarray(labels)
        for label in np.unique(labels):
            mask = labels == label
            values = residual[mask & np.isfinite(residual)]
            if len(values) == 0:
                continue
            rows.append({
                "bucket_size": bucket,
                "target": target,
                "method": method,
                "rank": rank,
                "triplet": triplet,
                "regime_type": regime_type,
                "regime": str(label),
                "n_obs": len(values),
                "residual_mean": float(np.mean(values)),
                "residual_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "mae": float(np.mean(np.abs(values))),
            })
    return rows


def _triplet_interpretability(triplet: SchemePair) -> str:
    signed = [
        signal for signal, family in triplet.as_dict().items()
        if family in ("pca", "pls", "ridge")
    ]
    return (
        "unrestricted signed: " + ", ".join(signed)
        if signed else "interpretable non-negative"
    )


def _standardized_trade_depth_diagnostics(panels: dict[str, DailyPanel]) -> pd.DataFrame:
    rows = []
    for bucket, panel in panels.items():
        trade = panel.levels["trade"]
        total = np.sum(np.abs(trade), axis=1)
        for split in sorted(panel.frame["split"].unique()):
            split_mask = panel.frame["split"].to_numpy() == split
            for ticker in sorted(panel.frame.loc[split_mask, "ticker"].unique()):
                mask = split_mask & (panel.frame["ticker"].to_numpy() == ticker)
                denom = float(np.sum(total[mask]))
                for level in range(10):
                    num = float(np.sum(np.abs(trade[mask, level])))
                    rows.append({
                        "bucket_size": bucket,
                        "ticker": ticker,
                        "split": split,
                        "level": level + 1,
                        "absolute_standardized_trade_ofi_share": num / denom if denom > 0 else np.nan,
                        "description": "standardized trade OFI share; not raw physical trade-depth mass",
                    })
    return pd.DataFrame(rows)


def _write_manifest(
    output: Path,
    config: V4Config,
    panels: dict[str, DailyPanel],
    tables: dict[str, pd.DataFrame],
    vaults: dict[str, TestVault],
    frozen_timestamp: str,
) -> None:
    train_end, val_end = _manifest_split_cutoffs(panels)
    split_dates = {}
    for bucket, panel in panels.items():
        split_dates[bucket] = {
            split: {
                "start": str(part["target_date"].min()),
                "end": str(part["target_date"].max()),
                "feature_start": str(part["date"].min()),
                "feature_end": str(part["date"].max()),
                "stock_days": int(len(part)),
            }
            for split, part in panel.frame.groupby("split")
        }
    agent_ledger_table = tables.get("agent_ledger", pd.DataFrame())
    agent_source_counts: dict[str, int] = {}
    if {"method", "validation_status", "source_family"}.issubset(agent_ledger_table.columns):
        evaluated_agent = agent_ledger_table[
            (agent_ledger_table["method"] == "agent")
            & (agent_ledger_table["validation_status"] == "evaluated")
        ]
        agent_source_counts = {
            str(source): int(count)
            for source, count in evaluated_agent["source_family"].value_counts().items()
        }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_utc": frozen_timestamp,
        "seed": config.seed,
        "agent_search": {
            "mode": config.agent_mode,
            "model": config.agent_model if config.agent_mode == "llm" else None,
            "dry_run": config.agent_dry_run,
            # Per-source counts of the evaluated "agent" candidates, so a reader
            # can verify the slate was genuinely LLM-driven (agent_llm_round*)
            # rather than filled by the deterministic fallback (agent_fallback_fill).
            "evaluated_candidates_by_source": agent_source_counts,
        },
        "data_dirs": config.data_dirs,
        "split_policy": SPLIT_POLICY,
        "split_basis": SPLIT_BASIS,
        "split_ratios": list(SPLIT_RATIOS),
        "train_end": train_end,
        "val_end": val_end,
        "split_dates": split_dates,
        "targets": list(TARGETS),
        "target_groups": {
            "short_horizon": list(SHORT_HORIZON_TARGETS),
            "daily": list(DAILY_TARGETS),
        },
        "primary_target": PRIMARY_TARGET,
        "positive_control_target": "ret_same_60s",
        "bucket_sizes": list(BUCKETS),
        "candidate_budgets": {
            "standard": CANDIDATE_BUDGET,
            "agent": CANDIDATE_BUDGET,
            "grid": CANDIDATE_BUDGET,
            "random": CANDIDATE_BUDGET,
        },
        "inference_settings": {
            "bootstrap_blocks": "ticker,target_date stock-day blocks",
            "bootstrap_replications": 200,
            "diebold_mariano": "post-freeze pairwise pooled loss differences",
            "one_se_loss_band": (
                "descriptive one-standard-error pooled-loss band by "
                "bucket_size,target; not the Hansen-Lunde-Nason MCS"
            ),
            "fdr": "Benjamini-Hochberg within target family",
        },
        "execution_model": EXECUTION_MODEL,
        "fill_assumption": FILL_ASSUMPTION,
        "queue_assumption": QUEUE_ASSUMPTION,
        "trade_depth_scope": "trade weights fixed to visible level 1; cancel and submit depths are weighted",
        "short_horizon_sample_policy": (
            "1min short-horizon targets use a common row intersection based on "
            "the longest configured forward horizon, currently ret_fwd_10m"
        ),
        "universe_limitation": "asset universe was not broadened in this implementation",
        "cost_grid": {
            "spread_multipliers": [0.0, 0.5, 1.0, 1.5],
            "fees": [0.0, 0.003, 0.006],
            "slippages": [0.0, 0.0025, 0.005, 0.01],
        },
        "thresholds": tables["thresholds"].to_dict("records"),
        "test_access": {
            bucket: vault.access_log for bucket, vault in vaults.items()
        },
        "test_policy": (
            "All candidates and asymmetric thresholds were selected on validation. "
            "Only frozen winners were evaluated once on test. Inference is post-freeze only."
        ),
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default), encoding="ascii"
    )


def _manifest_split_cutoffs(panels: dict[str, DailyPanel]) -> tuple[str, str]:
    first_panel = next(iter(panels.values()))
    train = first_panel.frame[first_panel.frame["split"] == "train"]
    validation = first_panel.frame[first_panel.frame["split"] == "val"]
    return str(train["target_date"].max()), str(validation["target_date"].max())


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _make_figures(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    if "MPLCONFIGDIR" not in os.environ:
        mpl_config = output / ".mplconfig"
        mpl_config.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_config)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = tables["locked_test_results"]
    pnl = tables["pnl_results"]
    cost = tables["cost_sensitivity"]

    validation = tables["validation_results"]
    standard = validation[validation["method"] == "standard"].copy()
    winners = standard.loc[
        standard.groupby(["bucket_size", "target"])["validation_r2_combined"].idxmax()
    ].copy()
    equal = standard[standard["triplet"] == "trade_l1|equal|equal"].copy()
    comparison = winners.merge(
        equal[["bucket_size", "target", "validation_r2_combined"]],
        on=["bucket_size", "target"],
        suffixes=("_winner", "_equal"),
    )
    comparison["label"] = comparison["bucket_size"] + "/" + comparison["target"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comparison))
    ax.bar(
        x - 0.2, comparison["validation_r2_combined_equal"], 0.4,
        label="Equal weight",
    )
    ax.bar(
        x + 0.2, comparison["validation_r2_combined_winner"], 0.4,
        label="Frozen validation winner",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(comparison["label"], rotation=45, ha="right")
    ax.set_ylabel("OOS R-squared")
    ax.set_title("Equal Weight versus Frozen Winner (Validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "equal_weight_vs_frozen_winner.png", dpi=180)
    plt.close(fig)

    daily_fig_targets = DAILY_TARGETS + DAILY_CONTEMP_TARGETS
    for filename, title, targets in (
        ("short_horizon_target_comparison.png", "Short-Horizon Targets", SHORT_HORIZON_TARGETS),
        ("daily_markout_target_comparison.png", "Daily Markout + Contemporaneous Targets", daily_fig_targets),
        ("markout_target_comparison.png", "Daily Markout + Contemporaneous Targets", daily_fig_targets),
    ):
        target_plot = test[test["target"].isin(targets)].groupby(
            "target", as_index=False
        )["test_r2"].mean()
        if target_plot.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(target_plot["target"], target_plot["test_r2"])
        ax.set_ylabel("Mean locked-test OOS R-squared")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)

    pnl_plot = pnl.groupby("method", as_index=False)[["gross_bps", "net_bps"]].mean()
    x = np.arange(len(pnl_plot))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, pnl_plot["gross_bps"], 0.4, label="Gross")
    ax.bar(x + 0.2, pnl_plot["net_bps"], 0.4, label="Net")
    ax.set_xticks(x)
    ax.set_xticklabels(pnl_plot["method"])
    ax.set_ylabel("Mean per-notional PnL (bps)")
    ax.set_title("Gross versus Net Locked-Test PnL (basis points)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "gross_vs_net_pnl.png", dpi=180)
    plt.close(fig)

    heat = cost.groupby(
        ["spread_multiplier", "fee"], as_index=False
    )["net_bps"].mean().pivot(
        index="fee", columns="spread_multiplier", values="net_bps"
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    image = ax.imshow(heat.values, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels(heat.columns)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels(heat.index)
    ax.set_xlabel("Spread multiplier")
    ax.set_ylabel("Fee per share per side")
    ax.set_title("Mean Net PnL Cost Sensitivity (bps)")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output / "cost_heatmap.png", dpi=180)
    plt.close(fig)


def _write_disclosure(output: Path) -> None:
    text = """# V4 Scope and Trade-Depth Disclosure

This experiment is preliminary evidence from the configured LOBSTER_Data
universe. It does not establish generality beyond the stocks, dates, and market
regimes in the current run. The asset universe was not broadened in this
implementation.

Trade OFI is fixed to level 1 with weights [1, 0, ..., 0]. Cancel and submit
OFI may use depth-weighted schemes across the ten visible levels. The
standardized_trade_depth_diagnostics output is a standardized OFI diagnostic,
not raw physical depth mass. The trade_depth_raw_audit output is a diagnostic
warning table computed from raw bucket OFI before standardization; non-level-1
trade OFI is not admitted as a weighting candidate.

All model and threshold selection used validation data. Only frozen winners
were evaluated on the locked test set. No post-test candidate revision,
re-ranking, or threshold adjustment is permitted. Bootstrap, Diebold-Mariano,
the one-standard-error pooled-loss band (a descriptive summary, not the
Hansen-Lunde-Nason model confidence set), and FDR summaries are post-freeze
inference only.

PnL uses execution_model=marketable_full_entry_exit_spread, fill assumption
"immediate full fill", and queue assumption "not modeled".

Contemporaneous targets (opcl_same, ret_same_60s, ret_same_5m, ret_same_30m)
pair OFI measured over an interval with the price change over that SAME interval.
Their OOS R-squared is explanatory/descriptive and is
NOT a tradeable forecast; only the forward targets carry a
predictability interpretation.

All PnL is reported as per-notional return in basis points (PnL divided by the
sum of active entry notionals, times 1e4). Dollar one-share PnL is retained in
the raw result tables for reference but is not the reported unit.
"""
    (output / "DISCLOSURE.md").write_text(text, encoding="ascii")


def _write_summary(output: Path, tables: dict[str, pd.DataFrame]) -> None:
    from .core import CONTEMP_TARGETS

    test = tables["locked_test_results"].sort_values("test_r2", ascending=False)
    pnl = tables["pnl_results"].sort_values("net_bps", ascending=False)
    best_test = test.iloc[0]

    forward = test[~test["target"].isin(CONTEMP_TARGETS)]
    contemp = test[test["target"].isin(CONTEMP_TARGETS)]
    best_forward = forward.iloc[0] if not forward.empty else None
    best_contemp = contemp.iloc[0] if not contemp.empty else None

    test_r2_cols = [c for c in test.columns if c.startswith("test_r2_")]
    ticker_count = len([
        c for c in test_r2_cols
        if c not in {"test_r2_trade", "test_r2_cancel", "test_r2_submit"}
    ])
    pnl_by_method = pnl.groupby("method")[["gross_bps", "net_bps"]].mean()

    lines = [
        "# V4 Experiment Summary",
        "",
        (
            "Preliminary demonstration using the configured LOBSTER_Data universe "
            f"with {ticker_count} tickers. Following Cucuringu et al., OOS R-squared "
            "is the headline metric; trading PnL is reported as a robustness check "
            "(economic significance), in per-notional basis points."
        ),
        "",
        "## Headline results (OOS R-squared)",
        "",
        (
            f"- Highest locked-test pooled OOS R-squared: {best_test['test_r2']:.4f} "
            f"for {best_test['bucket_size']} / {best_test['target']} / "
            f"{best_test['method']} ({best_test['triplet']})."
        ),
    ]
    if best_forward is not None:
        lines.append(
            f"- Best PREDICTIVE (forward) R-squared: {best_forward['test_r2']:.4f} "
            f"for {best_forward['bucket_size']} / {best_forward['target']}."
        )
    if best_contemp is not None:
        lines.append(
            f"- Best CONTEMPORANEOUS (explanatory) R-squared: "
            f"{best_contemp['test_r2']:.4f} for {best_contemp['bucket_size']} / "
            f"{best_contemp['target']}. Contemporaneous regressions pair OFI with "
            "the price move over the SAME window; they are descriptive, NOT a "
            "tradeable forecast."
        )
    lines.extend([
        "- Validation R-squared is generally negative; positive forward test cells "
        "are not by themselves evidence of broad predictability.",
        "",
        "## Robustness: economic significance (PnL in basis points)",
        "",
        "PnL is per-notional (return per unit notional) in basis points; it is a "
        "secondary, cost-sensitive check on the R-squared findings, not the headline.",
        "",
        "| Method | Mean gross (bps) | Mean net (bps) |",
        "|---|---:|---:|",
    ])
    for method, row in pnl_by_method.iterrows():
        lines.append(
            f"| {method} | {row['gross_bps']:.2f} | {row['net_bps']:.2f} |"
        )
    lines.extend([
        "",
        "## Scope limitation",
        "",
        "The reconstructed books contain ten visible levels. Trade is fixed to "
        "level 1; cancel/submit depths are weighted. See `run_manifest.json` for "
        "split dates, seeds, thresholds, cost grids, and frozen specifications.",
        "",
    ])
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="ascii")


def _default_config(args) -> V4Config:
    data_dirs = _load_data_dirs_from_universe(args.universe)
    return V4Config(
        data_dirs=data_dirs,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        seed=args.seed,
        rebuild_cache=args.rebuild_cache,
        agent_mode=args.agent_mode,
        agent_model=args.agent_model,
        agent_dry_run=args.agent_dry_run,
        buckets=tuple(args.buckets) if args.buckets else None,
        skip_contemp=args.skip_contemp,
        bootstrap_reps=args.bootstrap_reps,
    )


def _load_data_dirs_from_universe(universe_csv: str) -> dict[str, str]:
    universe_path = Path(universe_csv)
    if not universe_path.exists():
        raise FileNotFoundError(f"Universe CSV not found: {universe_csv}")
    frame = pd.read_csv(universe_path)
    required = {"ticker", "data_dir"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Universe CSV missing columns: {sorted(missing)}")
    data_dirs = {
        str(row["ticker"]): str(row["data_dir"])
        for _, row in frame.sort_values("ticker").iterrows()
    }
    if not data_dirs:
        raise ValueError(f"Universe CSV contains no tickers: {universe_csv}")
    return data_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the V4 OFI experiment")
    parser.add_argument("--output-dir", default="results/v4")
    parser.add_argument("--cache-dir", default="results/v4/cache")
    parser.add_argument("--universe", default="universe.csv")
    parser.add_argument("--seed", type=int, default=20260612)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--agent-mode",
        choices=("heuristic", "llm"),
        default="heuristic",
        help="'llm' uses the genuine LLM family-pair agent for the 'agent' "
        "search method (needs ANTHROPIC_API_KEY); 'heuristic' (default) uses "
        "the deterministic fallback.",
    )
    parser.add_argument("--agent-model", default="claude-sonnet-4-6")
    parser.add_argument(
        "--agent-dry-run",
        action="store_true",
        help="With --agent-mode llm, use fixed offline proposals (no API call).",
    )
    parser.add_argument(
        "--buckets",
        nargs="+",
        default=None,
        help="Run only these bucket sizes (default: all). "
        "Choices: 1min 5min 30min 1d 5min_intraday 30min_intraday",
    )
    parser.add_argument(
        "--skip-contemp",
        action="store_true",
        help="Drop contemporaneous targets (opcl_same, ret_same_*) — "
        "they are descriptive, not tradeable.",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=200,
        help="Number of bootstrap replications (default 200).",
    )
    args = parser.parse_args()
    run_experiment(_default_config(args))


if __name__ == "__main__":
    main()
