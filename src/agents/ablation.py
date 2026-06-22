from __future__ import annotations

import time
from copy import deepcopy

import numpy as np
import pandas as pd

from ..config import N_LEVELS
from ..data.split import DataSplit
from ..schemes import get_all_schemes
from ..schemes.base import WeightingScheme
from ..eval.approach_a import ApproachAResult, evaluate_approach_a
from .data_agent import CustomScheme


def _dirichlet_scheme(weights: np.ndarray, idx: int) -> CustomScheme:
    """Wrap a fixed weight vector as a CustomScheme."""
    w = weights.copy()

    def weight_fn(n_levels, **kwargs):
        return w

    return CustomScheme(f"random_{idx:03d}", weight_fn)


def random_search(
    split: DataSplit,
    n_samples: int = 50,
    return_type: str = "contemp",
    seed: int = 42,
) -> tuple[list[ApproachAResult], dict[str, WeightingScheme]]:
    """
    Draw n_samples random weight vectors from Dirichlet(1,...,1).
    Evaluate each via Approach A.
    """
    rng = np.random.default_rng(seed)
    results = []
    scheme_map: dict[str, WeightingScheme] = {}

    for i in range(n_samples):
        weights = rng.dirichlet(np.ones(N_LEVELS))
        scheme = _dirichlet_scheme(weights, i)
        scheme_map[scheme.name] = scheme
        try:
            result = evaluate_approach_a(split, scheme, return_type=return_type)
            results.append(result)
        except (ValueError, np.linalg.LinAlgError):
            continue

    results.sort(key=lambda r: r.oos_r2_combined, reverse=True)
    return results, scheme_map


def _power_law_scheme(alpha: float) -> CustomScheme:
    a = alpha

    def weight_fn(n_levels, **kwargs):
        k = np.arange(1, n_levels + 1, dtype=float)
        w = k ** (-a)
        return w / w.sum()

    return CustomScheme(f"grid_power_{alpha:.2f}", weight_fn)


def _exp_decay_scheme(lam: float) -> CustomScheme:
    la = lam

    def weight_fn(n_levels, **kwargs):
        k = np.arange(n_levels, dtype=float)
        w = np.exp(-la * k)
        return w / w.sum()

    return CustomScheme(f"grid_exp_{lam:.2f}", weight_fn)


def grid_search(
    split: DataSplit,
    return_type: str = "contemp",
) -> tuple[list[ApproachAResult], dict[str, WeightingScheme]]:
    """
    Evaluate: (a) all standard schemes, (b) power-law alpha 0.1..5.0,
    (c) exponential lambda 0.05..3.0.
    """
    results = []
    scheme_map: dict[str, WeightingScheme] = {}

    for scheme in get_all_schemes():
        scheme_map[scheme.name] = scheme
        try:
            result = evaluate_approach_a(split, scheme, return_type=return_type)
            results.append(result)
        except (ValueError, np.linalg.LinAlgError, NotImplementedError):
            continue

    for alpha in np.arange(0.1, 5.05, 0.1):
        scheme = _power_law_scheme(round(alpha, 2))
        scheme_map[scheme.name] = scheme
        try:
            result = evaluate_approach_a(split, scheme, return_type=return_type)
            results.append(result)
        except (ValueError, np.linalg.LinAlgError):
            continue

    for lam in np.arange(0.05, 3.05, 0.05):
        scheme = _exp_decay_scheme(round(lam, 2))
        scheme_map[scheme.name] = scheme
        try:
            result = evaluate_approach_a(split, scheme, return_type=return_type)
            results.append(result)
        except (ValueError, np.linalg.LinAlgError):
            continue

    results.sort(key=lambda r: r.oos_r2_combined, reverse=True)
    return results, scheme_map


def bayesian_search(
    split: DataSplit,
    n_trials: int = 50,
    return_type: str = "contemp",
    seed: int = 42,
) -> tuple[list[ApproachAResult], dict[str, WeightingScheme]]:
    """
    Use Optuna to optimise a parametric weight function.
    Search space: decay type × decay parameter × optional top-K truncation.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        return [], {}

    all_results: list[ApproachAResult] = []
    scheme_map: dict[str, WeightingScheme] = {}

    def objective(trial):
        decay_type = trial.suggest_categorical("decay_type", ["power_law", "exponential"])
        if decay_type == "power_law":
            param = trial.suggest_float("decay_param", 0.05, 5.0)
        else:
            param = trial.suggest_float("decay_param", 0.01, 3.0)
        top_k = trial.suggest_int("top_k", 3, N_LEVELS)

        def weight_fn(n_levels, **kwargs):
            k = np.arange(1, n_levels + 1, dtype=float)
            if decay_type == "power_law":
                w = k ** (-param)
            else:
                w = np.exp(-param * (k - 1))
            w[top_k:] = 0.0
            total = w.sum()
            if total > 0:
                w = w / total
            return w

        scheme = CustomScheme(
            f"bayes_{decay_type}_{param:.3f}_k{top_k}",
            weight_fn,
        )
        scheme_map[scheme.name] = scheme

        try:
            result = evaluate_approach_a(split, scheme, return_type=return_type)
            all_results.append(result)
            return result.oos_r2_combined
        except (ValueError, np.linalg.LinAlgError):
            return float("-inf")

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    all_results.sort(key=lambda r: r.oos_r2_combined, reverse=True)
    return all_results, scheme_map


def _estimate_n_params(scheme_name: str) -> int:
    """Estimate number of free parameters from scheme name."""
    from ..schemes.base import SCHEME_REGISTRY
    if scheme_name in SCHEME_REGISTRY:
        return SCHEME_REGISTRY[scheme_name].n_params
    for cls_name, cls in SCHEME_REGISTRY.items():
        if cls().name == scheme_name:
            return cls.n_params
    if scheme_name.startswith("random_"):
        return N_LEVELS
    if scheme_name.startswith("grid_power_"):
        return 1
    if scheme_name.startswith("grid_exp_"):
        return 1
    if scheme_name.startswith("bayes_"):
        return 3
    return -1


def run_ablation(
    split: DataSplit,
    n_budget: int = 50,
    return_type: str = "contemp",
) -> pd.DataFrame:
    """Run all 3 baselines with matched compute budget. Includes locked test R²."""
    rows = []

    t0 = time.time()
    random_res, random_schemes = random_search(
        split, n_samples=n_budget, return_type=return_type)
    t_random = time.time() - t0
    if random_res:
        best = random_res[0]
        test_r2 = np.nan
        best_scheme = random_schemes.get(best.scheme_name)
        if best_scheme is not None:
            try:
                test_result = evaluate_approach_a(
                    split, best_scheme, return_type=return_type, eval_segment="test")
                test_r2 = test_result.oos_r2_combined
            except (ValueError, np.linalg.LinAlgError):
                pass
        rows.append({
            "method": "random_search",
            "best_scheme": best.scheme_name,
            "best_oos_r2": best.oos_r2_combined,
            "test_oos_r2": test_r2,
            "n_params": _estimate_n_params(best.scheme_name),
            "n_evaluated": len(random_res),
            "wall_time_sec": round(t_random, 2),
        })

    t0 = time.time()
    grid_res, grid_schemes = grid_search(split, return_type=return_type)
    t_grid = time.time() - t0
    if grid_res:
        best = grid_res[0]
        test_r2 = np.nan
        best_scheme = grid_schemes.get(best.scheme_name)
        if best_scheme is not None:
            try:
                test_result = evaluate_approach_a(
                    split, best_scheme, return_type=return_type, eval_segment="test")
                test_r2 = test_result.oos_r2_combined
            except (ValueError, np.linalg.LinAlgError):
                pass
        rows.append({
            "method": "grid_search",
            "best_scheme": best.scheme_name,
            "best_oos_r2": best.oos_r2_combined,
            "test_oos_r2": test_r2,
            "n_params": _estimate_n_params(best.scheme_name),
            "n_evaluated": len(grid_res),
            "wall_time_sec": round(t_grid, 2),
        })

    t0 = time.time()
    bayes_res, bayes_schemes = bayesian_search(
        split, n_trials=n_budget, return_type=return_type)
    t_bayes = time.time() - t0
    if bayes_res:
        best = bayes_res[0]
        test_r2 = np.nan
        best_scheme = bayes_schemes.get(best.scheme_name)
        if best_scheme is not None:
            try:
                test_result = evaluate_approach_a(
                    split, best_scheme, return_type=return_type, eval_segment="test")
                test_r2 = test_result.oos_r2_combined
            except (ValueError, np.linalg.LinAlgError):
                pass
        rows.append({
            "method": "bayesian_search",
            "best_scheme": best.scheme_name,
            "best_oos_r2": best.oos_r2_combined,
            "test_oos_r2": test_r2,
            "n_params": _estimate_n_params(best.scheme_name),
            "n_evaluated": len(bayes_res),
            "wall_time_sec": round(t_bayes, 2),
        })

    return pd.DataFrame(rows)


def compare_agentic_vs_ablation(
    agentic_results: dict,
    ablation_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Side-by-side comparison: agentic best R² vs each baseline's best R²,
    with test R² and interpretability (parameter count).
    """
    rows = []

    if "final_rankings" in agentic_results and not agentic_results["final_rankings"].empty:
        rankings = agentic_results["final_rankings"]
        best_row = rankings.iloc[0]
        test_r2 = np.nan
        test_result = agentic_results.get("test_result")
        if test_result is not None:
            test_r2 = test_result.oos_r2_combined
        best_name = str(best_row.get("scheme", "unknown"))
        rows.append({
            "method": "agentic",
            "best_scheme": best_name,
            "best_oos_r2": best_row.get("oos_r2_combined", np.nan),
            "test_oos_r2": test_r2,
            "n_params": _estimate_n_params(best_name),
            "n_evaluated": sum(
                len(rr.results) for rr in agentic_results.get("rounds", [])
                if hasattr(rr, "results")
            ),
        })

    for _, row in ablation_df.iterrows():
        rows.append({
            "method": row["method"],
            "best_scheme": row["best_scheme"],
            "best_oos_r2": row["best_oos_r2"],
            "test_oos_r2": row.get("test_oos_r2", np.nan),
            "n_params": row.get("n_params", _estimate_n_params(str(row["best_scheme"]))),
            "n_evaluated": row["n_evaluated"],
        })

    return pd.DataFrame(rows)
