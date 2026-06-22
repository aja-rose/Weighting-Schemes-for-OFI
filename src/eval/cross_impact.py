from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from copy import deepcopy

from ..config import SIGNAL_TYPES, SIGNAL_IDX
from ..data.split import DataSplit
from ..schemes.base import WeightingScheme
from .ols import ols_fit, ols_predict, ols_fit_multi, ols_predict_multi
from .metrics import campbell_thompson_oos_r2
from .approach_a import _get_returns, _expanding_hist_mean


@dataclass
class CrossImpactResult:
    target_ticker: str
    source_tickers: list[str]
    sector: str
    oos_r2_own: float
    oos_r2_cross: float
    oos_r2_combined: float
    beta_own: float
    beta_cross: float
    n_obs: int


def compute_sector_avg_ofi(
    stock_signals: dict[str, np.ndarray],
    sector_map: dict[str, str],
    exclude_ticker: str,
) -> np.ndarray:
    target_sector = sector_map.get(exclude_ticker)
    if target_sector is None:
        return np.full_like(next(iter(stock_signals.values())), np.nan)

    peers = []
    for ticker, signal in stock_signals.items():
        if ticker == exclude_ticker:
            continue
        if sector_map.get(ticker) == target_sector:
            peers.append(signal)

    if len(peers) < 2:
        return np.full_like(next(iter(stock_signals.values())), np.nan)

    stacked = np.column_stack(peers)
    return np.nanmean(stacked, axis=1)


def evaluate_cross_impact(
    target_ticker: str,
    sector: str,
    source_tickers: list[str],
    own_signal_train: np.ndarray,
    own_signal_eval: np.ndarray,
    cross_signal_train: np.ndarray,
    cross_signal_eval: np.ndarray,
    ret_train: np.ndarray,
    ret_eval: np.ndarray,
) -> CrossImpactResult:
    valid_tr = (~np.isnan(ret_train) & ~np.isnan(own_signal_train) &
                ~np.isnan(cross_signal_train))
    valid_ev = (~np.isnan(ret_eval) & ~np.isnan(own_signal_eval) &
                ~np.isnan(cross_signal_eval))

    own_tr = own_signal_train[valid_tr]
    own_ev = own_signal_eval[valid_ev]
    cross_tr = cross_signal_train[valid_tr]
    cross_ev = cross_signal_eval[valid_ev]
    r_tr = ret_train[valid_tr]
    r_ev = ret_eval[valid_ev]

    hist_means = _expanding_hist_mean(r_tr, r_ev)

    # Own-only model
    alpha_own, beta_own = ols_fit(own_tr, r_tr)
    preds_own = ols_predict(own_ev, alpha_own, beta_own)
    r2_own = campbell_thompson_oos_r2(r_ev, preds_own, hist_means)

    # Cross-only model
    alpha_cross, beta_cross_val = ols_fit(cross_tr, r_tr)
    preds_cross = ols_predict(cross_ev, alpha_cross, beta_cross_val)
    r2_cross = campbell_thompson_oos_r2(r_ev, preds_cross, hist_means)

    # Combined model
    X_tr = np.column_stack([own_tr, cross_tr])
    X_ev = np.column_stack([own_ev, cross_ev])
    beta_combined = ols_fit_multi(X_tr, r_tr)
    preds_combined = ols_predict_multi(X_ev, beta_combined)
    r2_combined = campbell_thompson_oos_r2(r_ev, preds_combined, hist_means)

    return CrossImpactResult(
        target_ticker=target_ticker,
        source_tickers=source_tickers,
        sector=sector,
        oos_r2_own=r2_own,
        oos_r2_cross=r2_cross,
        oos_r2_combined=r2_combined,
        beta_own=float(beta_combined[1]) if len(beta_combined) > 1 else 0.0,
        beta_cross=float(beta_combined[2]) if len(beta_combined) > 2 else 0.0,
        n_obs=int(np.sum(valid_ev)),
    )


def _compute_weighted_signal(
    split_segment,
    scheme: WeightingScheme,
    train_segment,
    ret_train: np.ndarray,
) -> np.ndarray:
    """Compute combined OFI signal (equal-weight across signal types) for a split segment."""
    signals = np.zeros(len(split_segment.contemp_returns))
    for sig_name in SIGNAL_TYPES:
        j = SIGNAL_IDX[sig_name]
        s = deepcopy(scheme)
        z_tr_j = train_segment.z_ofi[:, j, :]
        s.fit(z_tr_j, returns=ret_train,
              bid_sizes=train_segment.avg_bid_sizes,
              ask_sizes=train_segment.avg_ask_sizes)
        z_j = split_segment.z_ofi[:, j, :]
        signals += s.transform(z_j)
    return signals / len(SIGNAL_TYPES)


def run_cross_impact_analysis(
    stock_splits: dict[str, DataSplit],
    scheme: WeightingScheme,
    sector_map: dict[str, str],
    return_type: str = "contemp",
) -> pd.DataFrame:
    # Compute per-stock weighted signals on train and eval segments
    train_signals = {}
    eval_signals = {}
    ret_trains = {}
    ret_evals = {}

    for ticker, split in stock_splits.items():
        ret_tr = _get_returns(split.train, return_type)
        ret_ev = _get_returns(split.val, return_type)
        ret_trains[ticker] = ret_tr
        ret_evals[ticker] = ret_ev

        train_signals[ticker] = _compute_weighted_signal(
            split.train, scheme, split.train, ret_tr)
        eval_signals[ticker] = _compute_weighted_signal(
            split.val, scheme, split.train, ret_tr)

    rows = []
    for ticker, split in stock_splits.items():
        sector = sector_map.get(ticker, "unknown")
        source_tickers = [t for t in stock_splits if t != ticker
                          and sector_map.get(t) == sector]
        if len(source_tickers) < 2:
            continue

        cross_train = compute_sector_avg_ofi(train_signals, sector_map, ticker)
        cross_eval = compute_sector_avg_ofi(eval_signals, sector_map, ticker)

        result = evaluate_cross_impact(
            target_ticker=ticker,
            sector=sector,
            source_tickers=source_tickers,
            own_signal_train=train_signals[ticker],
            own_signal_eval=eval_signals[ticker],
            cross_signal_train=cross_train,
            cross_signal_eval=cross_eval,
            ret_train=ret_trains[ticker],
            ret_eval=ret_evals[ticker],
        )
        rows.append({
            "ticker": result.target_ticker,
            "sector": result.sector,
            "n_peers": len(result.source_tickers),
            "oos_r2_own": result.oos_r2_own,
            "oos_r2_cross": result.oos_r2_cross,
            "oos_r2_combined": result.oos_r2_combined,
            "beta_own": result.beta_own,
            "beta_cross": result.beta_cross,
            "n_obs": result.n_obs,
        })

    return pd.DataFrame(rows)
