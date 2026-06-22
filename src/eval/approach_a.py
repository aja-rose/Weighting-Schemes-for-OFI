from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd

from ..config import SIGNAL_TYPES, SIGNAL_IDX
from ..schemes.base import WeightingScheme
from ..data.split import DataSplit
from .ols import ols_fit, ols_predict, ols_fit_multi, ols_predict_multi
from .metrics import campbell_thompson_oos_r2


@dataclass
class ApproachAResult:
    scheme_name: str
    weights_trade: np.ndarray
    weights_cancel: np.ndarray
    weights_submit: np.ndarray
    beta: np.ndarray               # (4,) [intercept, β_trade, β_cancel, β_submit]
    oos_r2_combined: float
    oos_r2_per_type: dict          # {"trade": float, "cancel": float, "submit": float}
    n_obs_train: int
    n_obs_eval: int
    actuals: np.ndarray
    predictions: np.ndarray
    historical_means: np.ndarray


def _get_returns(split_segment, return_type: str) -> np.ndarray:
    """Extract the appropriate return series from a StandardizedFeatures."""
    if return_type == "contemp":
        return split_segment.contemp_returns
    elif return_type == "forward":
        return split_segment.forward_returns
    elif return_type == "clcl":
        return split_segment.clcl
    elif return_type == "clop":
        return split_segment.clop
    elif return_type == "tm_opcl":
        return split_segment.tm_opcl
    else:
        raise ValueError(f"Unknown return_type: {return_type}")


def _expanding_hist_mean(train_returns: np.ndarray,
                         eval_returns: np.ndarray) -> np.ndarray:
    """Compute expanding historical mean for each eval observation."""
    cum = np.sum(train_returns)
    n = len(train_returns)
    hist_means = np.empty(len(eval_returns))
    for i in range(len(eval_returns)):
        hist_means[i] = cum / n
        cum += eval_returns[i]
        n += 1
    return hist_means


def evaluate_scheme_single_type(
    scheme: WeightingScheme,
    z_ofi_j_train: np.ndarray,
    ret_train: np.ndarray,
    z_ofi_j_eval: np.ndarray,
    ret_eval: np.ndarray,
    bid_train: np.ndarray = None,
    ask_train: np.ndarray = None,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit one scheme on one signal type. Returns
    (weights, oos_r2, actuals, preds, hist_means).
    """
    # Filter NaN rows
    valid_tr = ~(np.isnan(ret_train) | np.any(np.isnan(z_ofi_j_train), axis=1))
    valid_ev = ~(np.isnan(ret_eval) | np.any(np.isnan(z_ofi_j_eval), axis=1))

    z_tr = z_ofi_j_train[valid_tr]
    r_tr = ret_train[valid_tr]
    z_ev = z_ofi_j_eval[valid_ev]
    r_ev = ret_eval[valid_ev]

    bid_tr = bid_train[valid_tr] if bid_train is not None else None
    ask_tr = ask_train[valid_tr] if ask_train is not None else None

    scheme.fit(z_tr, returns=r_tr, bid_sizes=bid_tr, ask_sizes=ask_tr)
    weights = scheme.get_weights()

    signal_tr = scheme.transform(z_tr)
    signal_ev = scheme.transform(z_ev)

    alpha, beta = ols_fit(signal_tr, r_tr)
    preds = ols_predict(signal_ev, alpha, beta)

    hist_means = _expanding_hist_mean(r_tr, r_ev)
    oos_r2 = campbell_thompson_oos_r2(r_ev, preds, hist_means)

    return weights, oos_r2, r_ev, preds, hist_means


def evaluate_approach_a(
    split: DataSplit,
    scheme: WeightingScheme,
    return_type: str = "contemp",
    eval_segment: str = "val",
) -> ApproachAResult:
    """
    Full Approach A for one scheme.
    Stage 1: fit on each signal type independently.
    Stage 2: combine 3 aggregate signals via multivariate OLS.
    """
    train = split.train
    evl = split.val if eval_segment == "val" else split.test

    ret_train = _get_returns(train, return_type)
    ret_eval = _get_returns(evl, return_type)

    if ret_train is None or ret_eval is None:
        raise ValueError(
            f"return_type '{return_type}' not available in this split"
        )

    # Filter to rows where returns are valid
    valid_tr = ~np.isnan(ret_train)
    valid_ev = ~np.isnan(ret_eval)

    r_tr = ret_train[valid_tr]
    r_ev = ret_eval[valid_ev]

    # Stage 1: fit each signal type independently
    weights_per_type = {}
    signals_train = np.zeros((len(r_tr), 3))
    signals_eval = np.zeros((len(r_ev), 3))
    oos_r2_per_type = {}

    for sig_name in SIGNAL_TYPES:
        j = SIGNAL_IDX[sig_name]
        s = deepcopy(scheme)

        z_tr_j = train.z_ofi[valid_tr, j, :]
        z_ev_j = evl.z_ofi[valid_ev, j, :]
        bid_tr = train.avg_bid_sizes[valid_tr]
        ask_tr = train.avg_ask_sizes[valid_tr]

        w, r2_single, _, _, _ = evaluate_scheme_single_type(
            s, z_tr_j, r_tr, z_ev_j, r_ev,
            bid_train=bid_tr, ask_train=ask_tr,
        )

        weights_per_type[sig_name] = w
        signals_train[:, j] = s.transform(z_tr_j)
        signals_eval[:, j] = s.transform(z_ev_j)
        oos_r2_per_type[sig_name] = r2_single

    # Stage 2: multivariate OLS on the 3 aggregate signals
    beta = ols_fit_multi(signals_train, r_tr)
    preds = ols_predict_multi(signals_eval, beta)
    hist_means = _expanding_hist_mean(r_tr, r_ev)
    oos_r2_combined = campbell_thompson_oos_r2(r_ev, preds, hist_means)

    return ApproachAResult(
        scheme_name=scheme.name,
        weights_trade=weights_per_type["trade"],
        weights_cancel=weights_per_type["cancel"],
        weights_submit=weights_per_type["submit"],
        beta=beta,
        oos_r2_combined=oos_r2_combined,
        oos_r2_per_type=oos_r2_per_type,
        n_obs_train=len(r_tr),
        n_obs_eval=len(r_ev),
        actuals=r_ev,
        predictions=preds,
        historical_means=hist_means,
    )


def run_horse_race(
    split: DataSplit,
    schemes: list[WeightingScheme],
    bucket_size: str,
    return_types: list[str] | None = None,
) -> pd.DataFrame:
    """
    Run every scheme across all signal types and return types.
    Returns a results table.
    """
    if return_types is None:
        return_types = ["contemp"]
        if split.train.clcl is not None:
            return_types.extend(["clcl", "clop", "tm_opcl"])

    rows = []
    for scheme in schemes:
        for rt in return_types:
            try:
                result = evaluate_approach_a(split, scheme, return_type=rt)
            except (ValueError, np.linalg.LinAlgError):
                continue
            rows.append({
                "scheme": result.scheme_name,
                "return_type": rt,
                "oos_r2_trade": result.oos_r2_per_type.get("trade", np.nan),
                "oos_r2_cancel": result.oos_r2_per_type.get("cancel", np.nan),
                "oos_r2_submit": result.oos_r2_per_type.get("submit", np.nan),
                "oos_r2_combined": result.oos_r2_combined,
                "beta_trade": result.beta[1] if len(result.beta) > 1 else np.nan,
                "beta_cancel": result.beta[2] if len(result.beta) > 2 else np.nan,
                "beta_submit": result.beta[3] if len(result.beta) > 3 else np.nan,
            })

    return pd.DataFrame(rows)


def run_horse_race_best_combo(
    split: DataSplit,
    schemes: list[WeightingScheme],
    return_type: str = "contemp",
) -> pd.DataFrame:
    """
    Try all combinations of (scheme_trade, scheme_cancel, scheme_submit)
    and report which combination maximizes combined OOS R².
    """
    train = split.train
    evl = split.val

    ret_train = _get_returns(train, return_type)
    ret_eval = _get_returns(evl, return_type)

    valid_tr = ~np.isnan(ret_train)
    valid_ev = ~np.isnan(ret_eval)
    r_tr = ret_train[valid_tr]
    r_ev = ret_eval[valid_ev]

    # Pre-compute all signals per scheme per signal type
    fitted: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for scheme in schemes:
        fitted[scheme.name] = {}
        for sig_name in SIGNAL_TYPES:
            j = SIGNAL_IDX[sig_name]
            s = deepcopy(scheme)

            z_tr_j = train.z_ofi[valid_tr, j, :]
            z_ev_j = evl.z_ofi[valid_ev, j, :]

            s.fit(z_tr_j, returns=r_tr,
                  bid_sizes=train.avg_bid_sizes[valid_tr],
                  ask_sizes=train.avg_ask_sizes[valid_tr])
            fitted[scheme.name][sig_name] = (
                s.transform(z_tr_j),
                s.transform(z_ev_j),
            )

    scheme_names = [s.name for s in schemes]
    rows = []

    for s_trade, s_cancel, s_submit in product(scheme_names, repeat=3):
        sig_tr = np.column_stack([
            fitted[s_trade]["trade"][0],
            fitted[s_cancel]["cancel"][0],
            fitted[s_submit]["submit"][0],
        ])
        sig_ev = np.column_stack([
            fitted[s_trade]["trade"][1],
            fitted[s_cancel]["cancel"][1],
            fitted[s_submit]["submit"][1],
        ])

        beta = ols_fit_multi(sig_tr, r_tr)
        preds = ols_predict_multi(sig_ev, beta)
        hist_means = _expanding_hist_mean(r_tr, r_ev)
        r2 = campbell_thompson_oos_r2(r_ev, preds, hist_means)

        rows.append({
            "scheme_trade": s_trade,
            "scheme_cancel": s_cancel,
            "scheme_submit": s_submit,
            "oos_r2_combined": r2,
            "beta_trade": beta[1],
            "beta_cancel": beta[2],
            "beta_submit": beta[3],
        })

    df = pd.DataFrame(rows).sort_values("oos_r2_combined", ascending=False)
    return df.reset_index(drop=True)
