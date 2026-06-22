from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from .core import DailyPanel

EXECUTION_MODEL = "marketable_full_entry_exit_spread"
FILL_ASSUMPTION = "immediate full fill"
QUEUE_ASSUMPTION = "not modeled"
SPREAD_MULTIPLIERS = (0.0, 0.5, 1.0, 1.5)
FEES = (0.0, 0.003, 0.006)
SLIPPAGES = (0.0, 0.0025, 0.005, 0.01)


def positions(
    predictions: np.ndarray,
    long_threshold: float,
    short_threshold: float,
) -> np.ndarray:
    return np.where(
        predictions >= long_threshold,
        1.0,
        np.where(predictions <= short_threshold, -1.0, 0.0),
    )


def calibrate_thresholds(
    panel: DailyPanel,
    target: str,
    predictions: np.ndarray,
    spread_multiplier: float = 1.0,
    fee: float = 0.003,
    slippage: float = 0.0,
) -> tuple[float, float, float]:
    finite = predictions[np.isfinite(predictions)]
    if len(finite) == 0:
        return np.inf, -np.inf, 0.0
    positive = finite[finite >= 0]
    negative = finite[finite <= 0]
    long_grid = np.unique(np.r_[np.inf, np.quantile(positive, np.linspace(0, 0.9, 10))
                                if len(positive) else []])
    short_grid = np.unique(np.r_[-np.inf, np.quantile(negative, np.linspace(0.1, 1, 10))
                                 if len(negative) else []])
    best = (-np.inf, np.inf, -np.inf)
    for long_threshold in long_grid:
        for short_threshold in short_grid:
            result = evaluate_pnl(
                panel, target, predictions, float(long_threshold),
                float(short_threshold), spread_multiplier, fee, slippage
            )
            if result["net_pnl"] > best[0]:
                best = (result["net_pnl"], float(long_threshold), float(short_threshold))
    return best[1], best[2], best[0]


def evaluate_pnl(
    panel: DailyPanel,
    target: str,
    predictions: np.ndarray,
    long_threshold: float,
    short_threshold: float,
    spread_multiplier: float,
    fee: float,
    slippage: float,
) -> dict:
    contrib = pnl_contributions(
        panel, target, predictions, long_threshold, short_threshold,
        spread_multiplier, fee, slippage
    )
    if contrib.empty:
        return {
            "gross_pnl": 0.0,
            "notional": 0.0,
            "gross_bps": 0.0,
            "net_bps": 0.0,
            "spread_cost": 0.0,
            "fee_cost": 0.0,
            "slippage_cost": 0.0,
            "total_cost": 0.0,
            "net_pnl": 0.0,
            "gross_sharpe": 0.0,
            "net_sharpe": 0.0,
            "trade_count": 0,
            "turnover": 0.0,
            "position_change_count": 0.0,
            "hit_rate": 0.0,
            "holding_period_label": _holding_period_label(target),
            "breakeven_spread_multiplier": np.inf,
            "breakeven_all_in_cost_per_share": 0.0,
        }
    daily = contrib.groupby("target_date")[["gross_pnl", "net_pnl"]].sum()
    active = np.abs(contrib["position"].to_numpy(dtype=float))
    gross = contrib["gross_pnl"].to_numpy(dtype=float)
    n_trades = int(active.sum())
    gross_total = float(contrib["gross_pnl"].sum())
    notional_total = float(contrib["notional"].sum())
    net_total = float(contrib["net_pnl"].sum())

    def _bps(value: float) -> float:
        return (value / notional_total) * 1e4 if notional_total > 0 else 0.0

    fee_cost = float(contrib["fee_cost"].sum())
    slippage_cost = float(contrib["slippage_cost"].sum())
    spread_base = float(contrib["spread_base_cost"].sum())
    fixed_cost = fee_cost + slippage_cost
    breakeven_multiplier = (
        max((gross_total - fixed_cost) / spread_base, 0.0)
        if spread_base > 0 else np.inf
    )
    breakeven_all_in = max(gross_total / n_trades, 0.0) if n_trades else 0.0
    active_mask = active > 0
    return {
        "gross_pnl": gross_total,
        "notional": notional_total,
        "gross_bps": _bps(gross_total),
        "net_bps": _bps(net_total),
        "spread_cost": float(contrib["spread_cost"].sum()),
        "fee_cost": fee_cost,
        "slippage_cost": slippage_cost,
        "total_cost": float(contrib["total_cost"].sum()),
        "net_pnl": float(contrib["net_pnl"].sum()),
        "gross_sharpe": _sharpe(daily["gross_pnl"].to_numpy()),
        "net_sharpe": _sharpe(daily["net_pnl"].to_numpy()),
        "trade_count": n_trades,
        "turnover": float(contrib["position_change"].abs().sum()),
        "position_change_count": float(contrib["position_change"].abs().sum()),
        "hit_rate": float(np.mean(gross[active_mask] > 0)) if np.any(active_mask) else 0.0,
        "holding_period_label": _holding_period_label(target),
        "breakeven_spread_multiplier": breakeven_multiplier,
        "breakeven_all_in_cost_per_share": breakeven_all_in,
    }


def pnl_contributions(
    panel: DailyPanel,
    target: str,
    predictions: np.ndarray,
    long_threshold: float,
    short_threshold: float,
    spread_multiplier: float,
    fee: float,
    slippage: float,
) -> pd.DataFrame:
    pos = positions(predictions, long_threshold, short_threshold)
    entry = panel.frame[f"entry_{target}"].to_numpy(dtype=float)
    exit_price = panel.frame[f"exit_{target}"].to_numpy(dtype=float)
    entry_spread_col, exit_spread_col = _spread_columns(panel, target)
    entry_spread = panel.frame[entry_spread_col].to_numpy(dtype=float)
    exit_spread = panel.frame[exit_spread_col].to_numpy(dtype=float)
    valid = (
        np.isfinite(pos) & np.isfinite(entry) & np.isfinite(exit_price)
        & np.isfinite(entry_spread) & np.isfinite(exit_spread)
    )
    frame = panel.frame.loc[valid].reset_index(drop=True)
    pos = pos[valid]
    gross = pos * (exit_price[valid] - entry[valid])
    active = np.abs(pos)
    notional = active * np.abs(entry[valid])
    spread_base_cost = active * (
        entry_spread[valid] / 2.0 + exit_spread[valid] / 2.0
    )
    spread_cost = spread_multiplier * spread_base_cost
    fee_cost = active * 2.0 * fee
    slippage_cost = active * 2.0 * slippage
    cost = spread_cost + fee_cost + slippage_cost
    net = gross - cost
    order_cols = ["ticker", "target_date"]
    if "bucket_start_sec" in frame.columns:
        order_cols.append("bucket_start_sec")
    ordered = frame.assign(_row=np.arange(len(frame))).sort_values(order_cols)
    position_change = np.zeros(len(frame))
    for _, locs in ordered.groupby(["ticker", "target_date"]).groups.items():
        idx = ordered.loc[locs, "_row"].to_numpy(dtype=int)
        prior = np.r_[0.0, pos[idx][:-1]]
        position_change[idx] = pos[idx] - prior
    result = pd.DataFrame({
        "ticker": frame["ticker"].astype(str),
        "date": frame["date"].astype(str),
        "target_date": frame["target_date"].astype(str),
        "position": pos,
        "position_change": position_change,
        "gross_pnl": gross,
        "notional": notional,
        "spread_base_cost": spread_base_cost,
        "spread_cost": spread_cost,
        "fee_cost": fee_cost,
        "slippage_cost": slippage_cost,
        "total_cost": cost,
        "net_pnl": net,
    })
    if "bucket_start_sec" in frame.columns:
        result["bucket_start_sec"] = frame["bucket_start_sec"].to_numpy()
    else:
        result["bucket_start_sec"] = np.nan
    return result


def cost_sensitivity(
    panel: DailyPanel,
    target: str,
    predictions: np.ndarray,
    long_threshold: float,
    short_threshold: float,
) -> pd.DataFrame:
    rows = []
    for spread_multiplier, fee, slippage in product(
        SPREAD_MULTIPLIERS, FEES, SLIPPAGES
    ):
        metrics = evaluate_pnl(
            panel, target, predictions, long_threshold, short_threshold,
            spread_multiplier, fee, slippage
        )
        rows.append({
            "spread_multiplier": spread_multiplier,
            "fee": fee,
            "slippage": slippage,
            **metrics,
        })
    result = pd.DataFrame(rows)
    if len(result) != 48:
        raise AssertionError("Cost grid must contain exactly 48 scenarios")
    return result


def _sharpe(values: np.ndarray) -> float:
    if len(values) < 2 or np.std(values, ddof=1) <= 0:
        return 0.0
    return float(np.sqrt(252.0) * np.mean(values) / np.std(values, ddof=1))


def _holding_period_label(target: str) -> str:
    if target == "ret_fwd_60s":
        return "next 60-second bucket"
    if target == "ret_fwd_5m":
        return "next five 60-second buckets"
    if target == "ret_fwd_10m":
        return "next ten 60-second buckets"
    if target == "ret_same_60s":
        return "same 60-second bucket contemporaneous diagnostic"
    if target == "clop":
        return "close to next open"
    if target == "tm_opcl":
        return "next open to next close"
    if target == "clcl":
        return "close to next close"
    if target == "opcl_same":
        return "same-day open to close contemporaneous"
    if target == "ret_same_5m":
        return "same five-minute bucket contemporaneous"
    if target == "ret_same_30m":
        return "same thirty-minute bucket contemporaneous"
    if target == "ret_fwd_5m_bkt":
        return "next five-minute bucket"
    if target == "ret_fwd_15m_bkt":
        return "next three five-minute buckets"
    if target == "ret_fwd_30m_bkt":
        return "next thirty-minute bucket"
    return "target-specific"


def _spread_columns(panel: DailyPanel, target: str) -> tuple[str, str]:
    entry = f"entry_spread_{target}"
    exit_col = f"exit_spread_{target}"
    if entry in panel.frame.columns and exit_col in panel.frame.columns:
        return entry, exit_col
    return "entry_spread", "exit_spread"
