"""
Phase 4: PnL simulation — signal-based trading strategy evaluation.

Strategy:
    +1 share if weighted_OFI > threshold, -1 if < -threshold, flat otherwise.
    Hold for h minutes, close, repeat.
    Cost: half-spread per trade (full spread per round-trip).
    Equal capital per trade, no compounding.
    Threshold = 0 for the prototype (select on validation fold for full-scale).
"""

import numpy as np
import pandas as pd
from typing import Optional


def simulate_pnl(
    pred_df: pd.DataFrame,
    horizon: int = 1,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """
    Simulate a simple OFI-signal trading strategy.

    Parameters
    ----------
    pred_df : prediction DataFrame with columns
        scheme, horizon, actual, weighted_ofi, half_spread_pct
    horizon : forecast horizon to evaluate
    threshold : OFI magnitude threshold for trade entry

    Returns
    -------
    DataFrame with one row per scheme:
        scheme, gross_pnl_pct, cost_pct, net_pnl_pct,
        n_trades, sharpe_ratio, hit_rate
    """
    sub = pred_df[pred_df['horizon'] == horizon].copy()

    rows = []
    for scheme, grp in sub.groupby('scheme'):
        ofi = grp['weighted_ofi'].values
        actual = grp['actual'].values
        hsp = grp['half_spread_pct'].values

        position = np.where(
            ofi > threshold, 1.0,
            np.where(ofi < -threshold, -1.0, 0.0),
        )

        trading = position != 0
        n_trades = int(trading.sum())

        if n_trades == 0:
            rows.append({
                'scheme': scheme,
                'gross_pnl_pct': 0.0,
                'cost_pct': 0.0,
                'net_pnl_pct': 0.0,
                'n_trades': 0,
                'sharpe_ratio': np.nan,
                'hit_rate': np.nan,
            })
            continue

        gross = position * actual
        cost = np.where(trading, 2.0 * np.abs(hsp), 0.0)
        net = gross - cost

        net_trading = net[trading]
        std = float(net_trading.std())
        sharpe = float(net_trading.mean() / std) if std > 0 else np.nan
        hit = float((net_trading > 0).sum() / len(net_trading))

        rows.append({
            'scheme': scheme,
            'gross_pnl_pct': float(gross.sum()),
            'cost_pct': float(cost.sum()),
            'net_pnl_pct': float(net.sum()),
            'n_trades': n_trades,
            'sharpe_ratio': sharpe,
            'hit_rate': hit,
        })

    return pd.DataFrame(rows)


def pnl_by_stratum(
    pred_df: pd.DataFrame,
    horizon: int = 1,
    strata_col: Optional[str] = None,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """
    Run PnL simulation per stratum.

    Returns DataFrame with columns:
        scheme, [stratum,] gross_pnl_pct, cost_pct, net_pnl_pct,
        n_trades, sharpe_ratio, hit_rate
    """
    sub = pred_df[pred_df['horizon'] == horizon]

    if strata_col is None:
        return simulate_pnl(pred_df, horizon, threshold)

    parts = []
    for stratum, grp in sub.groupby(strata_col):
        pnl = simulate_pnl(grp, horizon, threshold)
        pnl['stratum'] = stratum
        parts.append(pnl)

    return pd.concat(parts, ignore_index=True)
