from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from ..config import SIGNAL_TYPES, SIGNAL_IDX
from ..data.standardize import StandardizedFeatures
from ..data.split import DataSplit
from ..schemes.base import WeightingScheme
from .approach_a import (
    ApproachAResult, evaluate_approach_a, evaluate_scheme_single_type,
    _get_returns, _expanding_hist_mean,
)
from .ols import ols_fit_multi, ols_predict_multi
from .metrics import campbell_thompson_oos_r2


def _concat_splits(stock_splits: dict[str, DataSplit],
                   tickers: list[str] | None = None) -> DataSplit:
    """Concatenate multiple stock DataSplits into one pooled split."""
    if tickers is None:
        tickers = list(stock_splits.keys())

    def _concat_features(segments: list[StandardizedFeatures]) -> StandardizedFeatures:
        dates = []
        for seg in segments:
            dates.extend(seg.dates)

        def _cat(arrays):
            valid = [a for a in arrays if a is not None]
            return np.concatenate(valid, axis=0) if valid else None

        return StandardizedFeatures(
            dates=dates,
            bucket_indices=np.concatenate([s.bucket_indices for s in segments]),
            z_ofi=np.concatenate([s.z_ofi for s in segments], axis=0),
            raw_ofi=np.concatenate([s.raw_ofi for s in segments], axis=0),
            contemp_returns=np.concatenate([s.contemp_returns for s in segments]),
            forward_returns=np.concatenate([s.forward_returns for s in segments]),
            clcl=_cat([s.clcl for s in segments]),
            clop=_cat([s.clop for s in segments]),
            tm_opcl=_cat([s.tm_opcl for s in segments]),
            avg_bid_sizes=np.concatenate([s.avg_bid_sizes for s in segments], axis=0),
            avg_ask_sizes=np.concatenate([s.avg_ask_sizes for s in segments], axis=0),
            spread_avg=np.concatenate([s.spread_avg for s in segments]),
            bucket_size=segments[0].bucket_size,
            zscore_window=segments[0].zscore_window,
        )

    trains = [stock_splits[t].train for t in tickers]
    vals = [stock_splits[t].val for t in tickers]
    tests = [stock_splits[t].test for t in tickers]

    all_train_dates = []
    all_val_dates = []
    all_test_dates = []
    for t in tickers:
        all_train_dates.extend(stock_splits[t].train_dates)
        all_val_dates.extend(stock_splits[t].val_dates)
        all_test_dates.extend(stock_splits[t].test_dates)

    return DataSplit(
        train=_concat_features(trains),
        val=_concat_features(vals),
        test=_concat_features(tests),
        train_dates=sorted(set(all_train_dates)),
        val_dates=sorted(set(all_val_dates)),
        test_dates=sorted(set(all_test_dates)),
    )


def evaluate_pooled(
    stock_splits: dict[str, DataSplit],
    scheme: WeightingScheme,
    return_type: str = "contemp",
) -> ApproachAResult:
    pooled_split = _concat_splits(stock_splits)
    return evaluate_approach_a(pooled_split, scheme, return_type=return_type)


def evaluate_by_liquidity_group(
    stock_splits: dict[str, DataSplit],
    scheme: WeightingScheme,
    liquidity_groups: dict[str, int],
    return_type: str = "contemp",
) -> dict[int, ApproachAResult]:
    groups: dict[int, list[str]] = {}
    for ticker, q in liquidity_groups.items():
        if ticker in stock_splits:
            groups.setdefault(q, []).append(ticker)

    results = {}
    for q, tickers in sorted(groups.items()):
        if len(tickers) == 0:
            continue
        group_split = _concat_splits(stock_splits, tickers)
        results[q] = evaluate_approach_a(
            group_split, deepcopy(scheme), return_type=return_type)
    return results


def evaluate_hierarchical(
    stock_splits: dict[str, DataSplit],
    scheme: WeightingScheme,
    shrinkage: float = 0.5,
    return_type: str = "contemp",
) -> dict[str, ApproachAResult]:
    # Fit pooled weights
    pooled_split = _concat_splits(stock_splits)
    pooled_train = pooled_split.train
    ret_train_pooled = _get_returns(pooled_train, return_type)
    valid_tr = ~np.isnan(ret_train_pooled)

    pooled_schemes = {}
    for sig_name in SIGNAL_TYPES:
        j = SIGNAL_IDX[sig_name]
        s = deepcopy(scheme)
        z_tr_j = pooled_train.z_ofi[valid_tr, j, :]
        r_tr = ret_train_pooled[valid_tr]
        s.fit(z_tr_j, returns=r_tr,
              bid_sizes=pooled_train.avg_bid_sizes[valid_tr],
              ask_sizes=pooled_train.avg_ask_sizes[valid_tr])
        pooled_schemes[sig_name] = s

    # Select shrinkage via validation R² if needed
    shrinkage_candidates = [0.2, 0.3, 0.5, 0.7, 0.8]
    if shrinkage not in shrinkage_candidates:
        shrinkage_candidates.append(shrinkage)

    results = {}
    for ticker, split in stock_splits.items():
        train = split.train
        evl = split.val
        ret_tr = _get_returns(train, return_type)
        ret_ev = _get_returns(evl, return_type)

        if ret_tr is None or ret_ev is None:
            continue

        valid_tr_t = ~np.isnan(ret_tr)
        valid_ev_t = ~np.isnan(ret_ev)
        r_tr_t = ret_tr[valid_tr_t]
        r_ev_t = ret_ev[valid_ev_t]

        if len(r_tr_t) < 10 or len(r_ev_t) < 5:
            continue

        # Find best shrinkage via validation
        best_shrink = shrinkage
        best_r2 = -np.inf

        for s_val in shrinkage_candidates:
            signals_ev = np.zeros((len(r_ev_t), 3))
            signals_tr = np.zeros((len(r_tr_t), 3))
            for sig_name in SIGNAL_TYPES:
                j = SIGNAL_IDX[sig_name]
                s = deepcopy(scheme)
                z_tr_j = train.z_ofi[valid_tr_t, j, :]
                s.fit(z_tr_j, returns=r_tr_t,
                      bid_sizes=train.avg_bid_sizes[valid_tr_t],
                      ask_sizes=train.avg_ask_sizes[valid_tr_t])
                pooled_s = pooled_schemes[sig_name]
                signals_tr[:, j] = (
                    s_val * pooled_s.transform(z_tr_j)
                    + (1 - s_val) * s.transform(z_tr_j)
                )
                signals_ev[:, j] = (
                    s_val * pooled_s.transform(evl.z_ofi[valid_ev_t, j, :])
                    + (1 - s_val) * s.transform(evl.z_ofi[valid_ev_t, j, :])
                )

            beta = ols_fit_multi(signals_tr, r_tr_t)
            preds = ols_predict_multi(signals_ev, beta)
            hist_means = _expanding_hist_mean(r_tr_t, r_ev_t)
            r2 = campbell_thompson_oos_r2(r_ev_t, preds, hist_means)
            if r2 > best_r2:
                best_r2 = r2
                best_shrink = s_val

        # Final evaluation with best shrinkage
        weights_per_type = {}
        signals_train = np.zeros((len(r_tr_t), 3))
        signals_eval = np.zeros((len(r_ev_t), 3))
        oos_r2_per_type = {}

        for sig_name in SIGNAL_TYPES:
            j = SIGNAL_IDX[sig_name]
            s = deepcopy(scheme)
            z_tr_j = train.z_ofi[valid_tr_t, j, :]
            z_ev_j = evl.z_ofi[valid_ev_t, j, :]
            s.fit(z_tr_j, returns=r_tr_t,
                  bid_sizes=train.avg_bid_sizes[valid_tr_t],
                  ask_sizes=train.avg_ask_sizes[valid_tr_t])
            w_ind = s.get_weights()
            pooled_s = pooled_schemes[sig_name]
            w_shrunk = (
                best_shrink * pooled_s.get_weights()
                + (1 - best_shrink) * w_ind
            )

            weights_per_type[sig_name] = w_shrunk
            signals_train[:, j] = (
                best_shrink * pooled_s.transform(z_tr_j)
                + (1 - best_shrink) * s.transform(z_tr_j)
            )
            signals_eval[:, j] = (
                best_shrink * pooled_s.transform(z_ev_j)
                + (1 - best_shrink) * s.transform(z_ev_j)
            )

            # Per-type OOS R²
            alpha_j, beta_j = np.linalg.lstsq(
                np.column_stack([np.ones(len(r_tr_t)), signals_train[:, j]]),
                r_tr_t, rcond=None)[0][[0, 1]]  # noqa: E501 — lstsq returns tuple
            preds_j = alpha_j + beta_j * signals_eval[:, j]
            hm_j = _expanding_hist_mean(r_tr_t, r_ev_t)
            oos_r2_per_type[sig_name] = campbell_thompson_oos_r2(r_ev_t, preds_j, hm_j)

        beta = ols_fit_multi(signals_train, r_tr_t)
        preds = ols_predict_multi(signals_eval, beta)
        hist_means = _expanding_hist_mean(r_tr_t, r_ev_t)
        r2_combined = campbell_thompson_oos_r2(r_ev_t, preds, hist_means)

        results[ticker] = ApproachAResult(
            scheme_name=f"{scheme.name}_hierarchical_s{best_shrink:.1f}",
            weights_trade=weights_per_type["trade"],
            weights_cancel=weights_per_type["cancel"],
            weights_submit=weights_per_type["submit"],
            beta=beta,
            oos_r2_combined=r2_combined,
            oos_r2_per_type=oos_r2_per_type,
            n_obs_train=len(r_tr_t),
            n_obs_eval=len(r_ev_t),
            actuals=r_ev_t,
            predictions=preds,
            historical_means=hist_means,
        )

    return results


def compare_estimation_specs(
    stock_splits: dict[str, DataSplit],
    scheme: WeightingScheme,
    liquidity_groups: dict[str, int],
) -> pd.DataFrame:
    rows = []

    # Pooled
    try:
        pooled = evaluate_pooled(stock_splits, scheme)
        rows.append({
            "spec": "pooled",
            "scheme": scheme.name,
            "ticker_or_group": "all",
            "oos_r2_combined": pooled.oos_r2_combined,
        })
    except (ValueError, np.linalg.LinAlgError):
        pass

    # By liquidity group
    try:
        by_group = evaluate_by_liquidity_group(
            stock_splits, scheme, liquidity_groups)
        for q, result in by_group.items():
            rows.append({
                "spec": "by_liquidity_group",
                "scheme": scheme.name,
                "ticker_or_group": f"Q{q}",
                "oos_r2_combined": result.oos_r2_combined,
            })
    except (ValueError, np.linalg.LinAlgError):
        pass

    # Hierarchical
    try:
        hierarchical = evaluate_hierarchical(stock_splits, scheme)
        for ticker, result in hierarchical.items():
            rows.append({
                "spec": "hierarchical",
                "scheme": result.scheme_name,
                "ticker_or_group": ticker,
                "oos_r2_combined": result.oos_r2_combined,
            })
    except (ValueError, np.linalg.LinAlgError):
        pass

    return pd.DataFrame(rows)
