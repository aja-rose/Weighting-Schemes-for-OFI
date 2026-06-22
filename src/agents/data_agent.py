from __future__ import annotations

import math
from copy import deepcopy
from typing import Callable

import numpy as np

from ..config import N_LEVELS, SIGNAL_TYPES, SIGNAL_IDX
from ..schemes.base import WeightingScheme
from ..data.split import DataSplit
from ..eval.approach_a import ApproachAResult, evaluate_approach_a
from .code_validator import build_sandbox


class CustomScheme(WeightingScheme):
    """Wraps an LLM-proposed compute_weights function in the WeightingScheme interface."""

    name = ""
    tier = 99
    n_params = 0

    def __init__(self, proposal_name: str, weight_fn: Callable):
        self.name = proposal_name
        self._weight_fn = weight_fn
        self._weights: np.ndarray | None = None

    def fit(
        self,
        z_ofi_j: np.ndarray,
        returns: np.ndarray = None,
        bid_sizes: np.ndarray = None,
        ask_sizes: np.ndarray = None,
    ) -> None:
        kwargs: dict = {}
        if z_ofi_j is not None:
            kwargs["ofi_train"] = z_ofi_j
        if returns is not None:
            kwargs["returns_train"] = returns
        if bid_sizes is not None:
            kwargs["bid_sizes_train"] = bid_sizes
        if ask_sizes is not None:
            kwargs["ask_sizes_train"] = ask_sizes

        K = z_ofi_j.shape[1] if z_ofi_j is not None else N_LEVELS
        weights = self._weight_fn(K, **kwargs)

        if not isinstance(weights, np.ndarray):
            weights = np.array(weights, dtype=float)
        w_sum = weights.sum()
        if w_sum > 0:
            weights = weights / w_sum
        self._weights = weights

    def get_weights(self) -> np.ndarray:
        if self._weights is None:
            raise RuntimeError("CustomScheme.fit() must be called before get_weights()")
        return self._weights


def make_weight_fn(code: str) -> Callable:
    """Compile validated code into a callable (n_levels, **kwargs) -> ndarray."""
    sandbox = build_sandbox(N_LEVELS)
    exec(code, sandbox)  # noqa: S102
    fn = sandbox["compute_weights"]
    return fn


def build_custom_scheme(proposal: dict) -> CustomScheme:
    """Wrap an LLM-proposed compute_weights in the WeightingScheme interface."""
    fn = make_weight_fn(proposal["code"])
    return CustomScheme(proposal["name"], fn)


def evaluate_custom_schemes(
    split: DataSplit,
    proposals: list[dict],
    return_type: str = "contemp",
) -> tuple[list[ApproachAResult], dict[str, CustomScheme]]:
    """
    For each accepted proposal: build a CustomScheme, run full Approach A
    (all 3 signal types + second-stage OLS).

    Returns (results, scheme_map) where scheme_map stores built CustomScheme
    objects for later test-set evaluation.
    """
    results = []
    scheme_map: dict[str, CustomScheme] = {}
    for proposal in proposals:
        try:
            scheme = build_custom_scheme(proposal)
            result = evaluate_approach_a(split, scheme, return_type=return_type)
            results.append(result)
            scheme_map[proposal["name"]] = scheme
        except Exception:
            continue
    return results, scheme_map


def merge_results(
    baseline: list[ApproachAResult],
    new: list[ApproachAResult],
) -> list[ApproachAResult]:
    """
    Combine baseline and new results, deduplicate by scheme name (keep latest),
    sort by combined OOS R².
    """
    by_name: dict[str, ApproachAResult] = {}
    for r in baseline:
        by_name[r.scheme_name] = r
    for r in new:
        by_name[r.scheme_name] = r

    merged = list(by_name.values())
    merged.sort(key=lambda r: r.oos_r2_combined, reverse=True)
    return merged
