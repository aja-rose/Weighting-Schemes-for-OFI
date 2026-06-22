from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy

import numpy as np
import pandas as pd

from ..config import SIGNAL_TYPES, SIGNAL_IDX
from ..data.split import DataSplit
from ..schemes.base import WeightingScheme
from .approach_a import evaluate_approach_a, _get_returns
from .ols import ols_fit_multi, ols_predict_multi


@dataclass
class PnLResult:
    scheme_name: str
    return_type: str
    n_trades: int
    gross_sharpe: float
    net_sharpe: float
    gross_pnl: float
    net_pnl: float
    avg_daily_turnover: float
    breakeven_spread: float
    daily_pnl: np.ndarray
    hit_rate: float


def simulate_pnl(
    signal: np.ndarray,
    returns: np.ndarray,
    spread: np.ndarray,
    dates: list[str],
    threshold: float = 0.0,
    fee_per_share: float = 0.003,
    scheme_name: str = "",
    return_type: str = "contemp",
    mid_price: np.ndarray | None = None,
) -> PnLResult:
    nan_mask = np.isnan(signal) | np.isnan(returns) | np.isnan(spread)
    if mid_price is not None:
        nan_mask |= np.isnan(mid_price)
    valid = ~nan_mask
    signal = signal[valid]
    returns = returns[valid]
    spread = spread[valid]
    if mid_price is not None:
        mid_price = mid_price[valid]
    dates_valid = [d for d, v in zip(dates, valid) if v]
    n = len(signal)

    if n == 0:
        return PnLResult(
            scheme_name=scheme_name, return_type=return_type,
            n_trades=0, gross_sharpe=0.0, net_sharpe=0.0,
            gross_pnl=0.0, net_pnl=0.0, avg_daily_turnover=0.0,
            breakeven_spread=0.0, daily_pnl=np.array([]), hit_rate=0.0,
        )

    position = np.where(signal > threshold, 1.0,
                        np.where(signal < -threshold, -1.0, 0.0))

    gross_pnl_vec = position * returns

    # Cost: half-spread at entry + half-spread at exit + fee
    # Position changes trigger costs
    # spread is in dollars and returns are fractional, so convert spread
    # to fractional units using mid_price if available, otherwise use
    # returns scale as a proxy
    if mid_price is not None:
        frac_spread = np.where(mid_price > 0, spread / mid_price, 0.0)
    else:
        frac_spread = spread
    pos_change = np.abs(np.diff(position, prepend=0.0))
    cost_per_change = frac_spread / 2.0 + fee_per_share * frac_spread
    cost_vec = pos_change * cost_per_change
    net_pnl_vec = gross_pnl_vec - cost_vec

    n_trades = int(np.sum(pos_change > 0))

    # Aggregate to daily
    unique_dates = sorted(set(dates_valid))
    dates_arr = np.array(dates_valid)
    daily_net = []
    daily_gross = []
    daily_turnover = []

    for d in unique_dates:
        mask = dates_arr == d
        daily_net.append(np.sum(net_pnl_vec[mask]))
        daily_gross.append(np.sum(gross_pnl_vec[mask]))
        daily_turnover.append(np.sum(pos_change[mask]))

    daily_net = np.array(daily_net)
    daily_gross = np.array(daily_gross)
    daily_turnover = np.array(daily_turnover)

    annualize = np.sqrt(252)
    gross_sharpe = (np.mean(daily_gross) / np.std(daily_gross) * annualize
                    if np.std(daily_gross) > 0 else 0.0)
    net_sharpe = (np.mean(daily_net) / np.std(daily_net) * annualize
                  if np.std(daily_net) > 0 else 0.0)

    total_correct = np.sum((position * returns) > 0)
    total_active = np.sum(np.abs(position) > 0)
    hit_rate = float(total_correct / total_active) if total_active > 0 else 0.0

    avg_turnover = float(np.mean(daily_turnover)) if len(daily_turnover) > 0 else 0.0

    be_spread = compute_breakeven_spread(
        signal, returns, dates_valid, threshold, fee_per_share,
        mid_price=mid_price)

    return PnLResult(
        scheme_name=scheme_name,
        return_type=return_type,
        n_trades=n_trades,
        gross_sharpe=float(gross_sharpe),
        net_sharpe=float(net_sharpe),
        gross_pnl=float(np.sum(gross_pnl_vec)),
        net_pnl=float(np.sum(net_pnl_vec)),
        avg_daily_turnover=avg_turnover,
        breakeven_spread=be_spread,
        daily_pnl=daily_net,
        hit_rate=hit_rate,
    )


def compute_breakeven_spread(
    signal: np.ndarray,
    returns: np.ndarray,
    dates: list[str],
    threshold: float = 0.0,
    fee_per_share: float = 0.003,
    mid_price: np.ndarray | None = None,
) -> float:
    position = np.where(signal > threshold, 1.0,
                        np.where(signal < -threshold, -1.0, 0.0))
    gross_pnl_vec = position * returns
    pos_change = np.abs(np.diff(position, prepend=0.0))

    total_gross = np.sum(gross_pnl_vec)
    total_changes = np.sum(pos_change)

    if total_changes == 0:
        return 0.0

    # breakeven: total_gross = total_changes * frac_spread * (0.5 + fee)
    # Returns breakeven fractional spread; multiply by avg mid_price to
    # get dollar breakeven spread.
    factor = 0.5 + fee_per_share
    if factor == 0:
        return 0.0

    be_frac = total_gross / (total_changes * factor)
    if mid_price is not None and len(mid_price) > 0:
        avg_mid = float(np.nanmean(mid_price))
        if avg_mid > 0:
            return max(float(be_frac * avg_mid), 0.0)
    return max(float(be_frac), 0.0)


def _build_signal_from_scheme(
    split: DataSplit,
    scheme: WeightingScheme,
    return_type: str,
    eval_segment: str = "test",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Fit scheme on training data, produce combined signal on eval segment."""
    train = split.train
    evl = split.test if eval_segment == "test" else split.val

    ret_train = _get_returns(train, return_type)
    ret_eval = _get_returns(evl, return_type)

    valid_tr = ~np.isnan(ret_train)
    valid_ev = ~np.isnan(ret_eval)
    r_tr = ret_train[valid_tr]

    signals_train = np.zeros((int(np.sum(valid_tr)), 3))
    signals_eval = np.zeros((int(np.sum(valid_ev)), 3))

    for sig_name in SIGNAL_TYPES:
        j = SIGNAL_IDX[sig_name]
        s = deepcopy(scheme)
        z_tr_j = train.z_ofi[valid_tr, j, :]
        z_ev_j = evl.z_ofi[valid_ev, j, :]
        s.fit(z_tr_j, returns=r_tr,
              bid_sizes=train.avg_bid_sizes[valid_tr],
              ask_sizes=train.avg_ask_sizes[valid_tr])
        signals_train[:, j] = s.transform(z_tr_j)
        signals_eval[:, j] = s.transform(z_ev_j)

    beta = ols_fit_multi(signals_train, r_tr)
    combined_signal = ols_predict_multi(signals_eval, beta)

    eval_returns = ret_eval[valid_ev]
    eval_spread = evl.spread_avg[valid_ev]
    eval_mid = evl.mid_price[valid_ev]
    eval_dates = [d for d, v in zip(evl.dates, valid_ev) if v]

    return combined_signal, eval_returns, eval_spread, eval_dates, eval_mid


def run_pnl_analysis(
    split: DataSplit,
    schemes: list[WeightingScheme],
    return_type: str = "contemp",
    threshold: float = 0.0,
    eval_segment: str = "test",
) -> tuple[pd.DataFrame, list[PnLResult]]:
    rows = []
    pnl_results = []
    for scheme in schemes:
        try:
            signal, returns, spread, dates, mid = _build_signal_from_scheme(
                split, scheme, return_type, eval_segment)
            result = simulate_pnl(
                signal, returns, spread, dates,
                threshold=threshold,
                scheme_name=scheme.name,
                return_type=return_type,
                mid_price=mid,
            )
            pnl_results.append(result)
            rows.append({
                "scheme": result.scheme_name,
                "n_trades": result.n_trades,
                "gross_sharpe": result.gross_sharpe,
                "net_sharpe": result.net_sharpe,
                "gross_pnl": result.gross_pnl,
                "net_pnl": result.net_pnl,
                "breakeven_spread": result.breakeven_spread,
                "hit_rate": result.hit_rate,
                "avg_daily_turnover": result.avg_daily_turnover,
            })
        except (ValueError, np.linalg.LinAlgError):
            continue

    return pd.DataFrame(rows), pnl_results


def daily_pnl_timeseries(result: PnLResult) -> pd.DataFrame:
    n = len(result.daily_pnl)
    cumulative = np.cumsum(result.daily_pnl)
    return pd.DataFrame({
        "day_index": np.arange(n),
        "daily_net_pnl": result.daily_pnl,
        "cumulative_pnl": cumulative,
    })
