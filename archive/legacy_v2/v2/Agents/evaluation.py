"""
Evaluation module: regression, R² computation, and stratified analysis.

Runs expanding-window regressions of forward returns on weighted OFI,
computes out-of-sample R², and stratifies by liquidity, time-of-day,
and volatility regime.
"""

import numpy as np
from typing import Optional


def ols_r_squared(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Simple OLS: y = α + β*x + ε
    Returns dict with r_squared, beta, alpha, n_obs.
    """
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean, y_clean = x[mask], y[mask]
    n = len(x_clean)
    if n < 3:
        return {"r_squared": np.nan, "beta": np.nan, "alpha": np.nan, "n_obs": n}

    x_mean = x_clean.mean()
    y_mean = y_clean.mean()
    ss_xy = ((x_clean - x_mean) * (y_clean - y_mean)).sum()
    ss_xx = ((x_clean - x_mean) ** 2).sum()

    if ss_xx == 0:
        return {"r_squared": 0.0, "beta": 0.0, "alpha": y_mean, "n_obs": n}

    beta = ss_xy / ss_xx
    alpha = y_mean - beta * x_mean
    y_hat = alpha + beta * x_clean
    ss_res = ((y_clean - y_hat) ** 2).sum()
    ss_tot = ((y_clean - y_mean) ** 2).sum()

    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"r_squared": r2, "beta": beta, "alpha": alpha, "n_obs": n}


def out_of_sample_r_squared(
    x: np.ndarray,
    y: np.ndarray,
    min_train: int = 20,
) -> dict:
    """
    Expanding-window OOS R²:
      - Train on [0..t], predict t+1
      - Collect OOS predictions, compute R² on the full OOS set

    For the mock data with 100 steps, we start predicting from step min_train onward.
    """
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean, y_clean = x[mask], y[mask]
    n = len(x_clean)

    if n < min_train + 5:
        return {"oos_r_squared": np.nan, "n_oos": 0, "is_r_squared": np.nan}

    # In-sample R² on full data (for comparison)
    is_result = ols_r_squared(x_clean, y_clean)

    oos_preds = []
    oos_actuals = []

    for t in range(min_train, n - 1):
        x_train, y_train = x_clean[:t], y_clean[:t]
        reg = ols_r_squared(x_train, y_train)
        if np.isnan(reg["beta"]):
            continue
        pred = reg["alpha"] + reg["beta"] * x_clean[t]
        oos_preds.append(pred)
        oos_actuals.append(y_clean[t])

    oos_preds = np.array(oos_preds)
    oos_actuals = np.array(oos_actuals)

    if len(oos_preds) < 3:
        return {"oos_r_squared": np.nan, "n_oos": 0, "is_r_squared": is_result["r_squared"]}

    ss_res = ((oos_actuals - oos_preds) ** 2).sum()
    ss_tot = ((oos_actuals - oos_actuals.mean()) ** 2).sum()
    oos_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "oos_r_squared": round(oos_r2, 6),
        "is_r_squared": round(is_result["r_squared"], 6),
        "n_oos": len(oos_preds),
        "beta": round(is_result["beta"], 6),
    }


def stratified_evaluation(
    weighted_ofi: np.ndarray,
    forward_returns: dict[str, np.ndarray],
    metadata: dict,
    horizons: list[int] = [1, 5, 10],
) -> dict:
    """
    Full stratified evaluation of a single weighting scheme.

    Returns nested dict:
      {
        "overall": {horizon: {r2, beta, n_obs}},
        "by_liquidity": {quartile: {horizon: {...}}},
        "by_time_of_day": {period: {horizon: {...}}},
        "by_volatility": {regime: {horizon: {...}}},
      }
    """
    results = {"overall": {}, "by_liquidity": {}, "by_time_of_day": {}, "by_volatility": {}}

    for h in horizons:
        key = f"r_{h}"
        y = forward_returns[key]
        results["overall"][key] = out_of_sample_r_squared(weighted_ofi, y)

    # Stratify by liquidity quartile
    liq = metadata["liquidity_quartile"]
    for q in sorted(np.unique(liq)):
        mask = liq == q
        results["by_liquidity"][int(q)] = {}
        for h in horizons:
            key = f"r_{h}"
            y = forward_returns[key]
            results["by_liquidity"][int(q)][key] = ols_r_squared(
                weighted_ofi[mask], y[mask]
            )

    # Stratify by time of day
    tod = metadata["time_of_day"]
    for period in ["open", "midday", "close"]:
        mask = tod == period
        results["by_time_of_day"][period] = {}
        for h in horizons:
            key = f"r_{h}"
            y = forward_returns[key]
            results["by_time_of_day"][period][key] = ols_r_squared(
                weighted_ofi[mask], y[mask]
            )

    # Stratify by volatility regime
    vol = metadata["volatility_regime"]
    for regime in ["low", "medium", "high"]:
        mask = vol == regime
        results["by_volatility"][regime] = {}
        for h in horizons:
            key = f"r_{h}"
            y = forward_returns[key]
            results["by_volatility"][regime][key] = ols_r_squared(
                weighted_ofi[mask], y[mask]
            )

    return results


def rank_schemes(all_results: dict[str, dict], horizon: str = "r_1") -> list[dict]:
    """
    Rank schemes by OOS R² for a given horizon.
    Returns sorted list of {name, oos_r2, is_r2, beta}.
    """
    rankings = []
    for name, result in all_results.items():
        overall = result["overall"].get(horizon, {})
        rankings.append({
            "name": name,
            "oos_r_squared": overall.get("oos_r_squared", np.nan),
            "is_r_squared": overall.get("is_r_squared", np.nan),
            "beta": overall.get("beta", np.nan),
        })

    rankings.sort(key=lambda x: x["oos_r_squared"] if not np.isnan(x["oos_r_squared"]) else -999, reverse=True)
    return rankings


def compile_evaluation_summary(all_results: dict[str, dict], horizons: list[int] = [1, 5, 10]) -> dict:
    """
    Build the structured JSON summary the Evaluation Agent returns.
    """
    summary = {
        "rankings": {},
        "strata_patterns": [],
        "all_results": {},
    }

    for h in horizons:
        key = f"r_{h}"
        summary["rankings"][key] = rank_schemes(all_results, key)

    # Detect strata patterns for the Hypothesis Agent
    for name, result in all_results.items():
        by_liq = result.get("by_liquidity", {})
        liq_r2s = {}
        for q, hr in by_liq.items():
            r1 = hr.get("r_1", {})
            liq_r2s[q] = r1.get("r_squared", np.nan)

        if liq_r2s:
            best_q = max(liq_r2s, key=lambda k: liq_r2s[k] if not np.isnan(liq_r2s[k]) else -999)
            worst_q = min(liq_r2s, key=lambda k: liq_r2s[k] if not np.isnan(liq_r2s[k]) else 999)
            if not np.isnan(liq_r2s[best_q]) and not np.isnan(liq_r2s[worst_q]):
                spread = liq_r2s[best_q] - liq_r2s[worst_q]
                if spread > 0.01:
                    summary["strata_patterns"].append({
                        "scheme": name,
                        "pattern": "liquidity_dependent",
                        "best_quartile": int(best_q),
                        "worst_quartile": int(worst_q),
                        "r2_spread": round(spread, 4),
                    })

    # Sanitize for JSON serialization
    summary["all_results"] = _sanitize_for_json(all_results)
    return summary


def _sanitize_for_json(obj):
    """Convert numpy types to Python natives for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj) if not np.isnan(obj) else None
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, float) and np.isnan(obj):
        return None
    return obj
