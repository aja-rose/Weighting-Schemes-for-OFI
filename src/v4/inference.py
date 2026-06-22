from __future__ import annotations

from itertools import combinations
from math import erfc, sqrt

import numpy as np
import pandas as pd

from .core import DAILY_TARGETS, SHORT_HORIZON_TARGETS, oos_r2

ROW_KEYS = ["ticker", "target_date"]


def build_prediction_table(
    panel,
    target: str,
    bucket_size: str,
    method: str,
    triplet: str,
    predictions: np.ndarray,
    benchmark: np.ndarray,
) -> pd.DataFrame:
    frame = panel.frame.reset_index(drop=True)
    rows = pd.DataFrame({
        "bucket_size": bucket_size,
        "target": target,
        "method": method,
        "triplet": triplet,
        "ticker": frame["ticker"].astype(str),
        "date": frame["date"].astype(str),
        "target_date": frame["target_date"].astype(str),
        "actual": frame[target].to_numpy(dtype=float),
        "prediction": np.asarray(predictions, dtype=float),
        "benchmark": np.asarray(benchmark, dtype=float),
    })
    if "bucket_start_sec" in frame.columns:
        rows["bucket_start_sec"] = frame["bucket_start_sec"].to_numpy()
    else:
        rows["bucket_start_sec"] = np.nan
    rows["error"] = rows["actual"] - rows["prediction"]
    rows["benchmark_error"] = rows["actual"] - rows["benchmark"]
    rows["model_loss"] = rows["error"] ** 2
    rows["benchmark_loss"] = rows["benchmark_error"] ** 2
    finite_cols = ["actual", "prediction", "benchmark", "model_loss", "benchmark_loss"]
    return rows[np.all(np.isfinite(rows[finite_cols]), axis=1)].reset_index(drop=True)


def block_bootstrap_oos_r2(
    predictions: pd.DataFrame,
    n_boot: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for keys, group in predictions.groupby(["bucket_size", "target", "method", "triplet"]):
        blocks = _blocks(group)
        values = []
        for _ in range(n_boot):
            sample = _resample_blocks(blocks, rng)
            values.append(oos_r2(sample["actual"].to_numpy(), sample["prediction"].to_numpy(), sample["benchmark"].to_numpy()))
        rows.append(_ci_row(keys, values, "oos_r2"))
    return pd.DataFrame(rows)


def block_bootstrap_metric_difference(
    predictions: pd.DataFrame,
    n_boot: int = 200,
    seed: int = 1,
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for (bucket, target), group in predictions.groupby(["bucket_size", "target"]):
        candidates = sorted(group[["method", "triplet"]].drop_duplicates().itertuples(index=False, name=None))
        for a, b in combinations(candidates, 2):
            left = _candidate(group, a).rename(columns={
                "prediction": "prediction_a", "model_loss": "model_loss_a"
            })
            right = _candidate(group, b).rename(columns={
                "prediction": "prediction_b", "model_loss": "model_loss_b"
            })
            aligned = left.merge(
                right[["ticker", "target_date", "bucket_start_sec", "prediction_b", "model_loss_b"]],
                on=["ticker", "target_date", "bucket_start_sec"],
                how="inner",
            )
            if aligned.empty:
                continue
            blocks = _blocks(aligned)
            r2_diff = []
            mse_diff = []
            for _ in range(n_boot):
                sample = _resample_blocks(blocks, rng)
                r2_a = oos_r2(sample["actual"].to_numpy(), sample["prediction_a"].to_numpy(), sample["benchmark"].to_numpy())
                r2_b = oos_r2(sample["actual"].to_numpy(), sample["prediction_b"].to_numpy(), sample["benchmark"].to_numpy())
                r2_diff.append(r2_a - r2_b)
                mse_diff.append(float(sample["model_loss_a"].mean() - sample["model_loss_b"].mean()))
            base = {
                "bucket_size": bucket,
                "target": target,
                "method_a": a[0],
                "triplet_a": a[1],
                "method_b": b[0],
                "triplet_b": b[1],
                "n_obs": int(len(aligned)),
            }
            rows.append({**base, **_ci_values(r2_diff, "r2_diff"), **_ci_values(mse_diff, "mse_diff")})
    return pd.DataFrame(rows)


def diebold_mariano_pairwise(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (bucket, target), group in predictions.sort_values(
        ["ticker", "target_date", "bucket_start_sec", "method", "triplet"]
    ).groupby(["bucket_size", "target"]):
        lags = _dm_lags_for_target(target)
        candidates = sorted(group[["method", "triplet"]].drop_duplicates().itertuples(index=False, name=None))
        for a, b in combinations(candidates, 2):
            left = _candidate(group, a).rename(columns={"model_loss": "loss_a"})
            right = _candidate(group, b).rename(columns={"model_loss": "loss_b"})
            aligned = left.merge(
                right[["ticker", "target_date", "bucket_start_sec", "loss_b"]],
                on=["ticker", "target_date", "bucket_start_sec"],
                how="inner",
            ).sort_values(["ticker", "target_date", "bucket_start_sec"])
            diff = (aligned["loss_a"] - aligned["loss_b"]).to_numpy(dtype=float)
            stat, p_value = _dm_stat(diff, lags)
            rows.append({
                "bucket_size": bucket,
                "target": target,
                "method_a": a[0],
                "triplet_a": a[1],
                "method_b": b[0],
                "triplet_b": b[1],
                "n_obs": int(len(diff)),
                "lags": lags,
                "dm_stat": stat,
                "p_value": p_value,
                "interpretation": "positive statistic means method A has higher loss; pooled DM does not model cross-ticker dependence",
            })
    return pd.DataFrame(rows)


def one_se_loss_band(predictions: pd.DataFrame) -> pd.DataFrame:
    """Descriptive one-standard-error pooled-loss band per (bucket, target).

    This is NOT the Hansen-Lunde-Nason (2011) Model Confidence Set: it does not
    run the iterative elimination, the range/semi-quadratic statistic, or the
    bootstrap distribution of the max-t. It simply flags candidates whose mean
    pooled loss lies within one pooled standard error of the best candidate, as a
    descriptive summary of how tightly the candidates cluster. It carries no MCS
    coverage guarantee and is reported as such.
    """
    rows = []
    for (bucket, target), group in predictions.groupby(["bucket_size", "target"]):
        losses = group.assign(candidate=group["method"] + "|" + group["triplet"])
        means = losses.groupby("candidate")["model_loss"].mean().sort_values()
        if means.empty:
            continue
        best = float(means.iloc[0])
        scale = float(losses["model_loss"].std(ddof=1) / sqrt(max(len(losses), 1))) if len(losses) > 1 else 0.0
        threshold = best + max(scale, 0.0)
        for candidate, mean_loss in means.items():
            method, triplet = candidate.split("|", 1)
            rows.append({
                "bucket_size": bucket,
                "target": target,
                "method": method,
                "triplet": triplet,
                "mean_loss": float(mean_loss),
                "within_one_se_band": bool(mean_loss <= threshold),
                "method_note": "descriptive one-SE pooled-loss band; not the Hansen-Lunde-Nason MCS",
            })
    return pd.DataFrame(rows)


def block_bootstrap_pnl(
    contributions: pd.DataFrame,
    n_boot: int = 200,
    seed: int = 2,
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for keys, group in contributions.groupby(["bucket_size", "target", "method", "triplet"]):
        blocks = _blocks(group)
        net_values = []
        gross_values = []
        mean_daily_values = []
        for _ in range(n_boot):
            sample = _resample_blocks(blocks, rng)
            gross_values.append(float(sample["gross_pnl"].sum()))
            net_values.append(float(sample["net_pnl"].sum()))
            mean_daily_values.append(float(sample.groupby("target_date")["net_pnl"].sum().mean()))
        rows.append({
            "bucket_size": keys[0],
            "target": keys[1],
            "method": keys[2],
            "triplet": keys[3],
            "gross_pnl": float(group["gross_pnl"].sum()),
            "net_pnl": float(group["net_pnl"].sum()),
            "mean_daily_net_pnl": float(group.groupby("target_date")["net_pnl"].sum().mean()),
            **_ci_values(gross_values, "gross_pnl"),
            **_ci_values(net_values, "net_pnl"),
            **_ci_values(mean_daily_values, "mean_daily_net_pnl"),
            "bootstrap_policy": "frozen thresholds only; no threshold recalibration inside bootstrap samples",
        })
    return pd.DataFrame(rows)


def multiple_testing_fdr(dm_table: pd.DataFrame) -> pd.DataFrame:
    if dm_table.empty:
        return pd.DataFrame()
    rows = []
    table = dm_table.copy()
    table["target_family"] = np.where(table["target"].isin(SHORT_HORIZON_TARGETS), "short_horizon", "daily")
    for family, group in table.groupby("target_family"):
        p = group["p_value"].to_numpy(dtype=float)
        order = np.argsort(p)
        m = len(p)
        adjusted = np.empty(m)
        running = 1.0
        for rank in range(m - 1, -1, -1):
            idx = order[rank]
            running = min(running, p[idx] * m / (rank + 1))
            adjusted[idx] = running
        out = group.copy()
        out["target_family"] = family
        out["bh_q_value"] = adjusted
        out["label"] = "post-freeze confirmatory inference, not online control of agent proposals"
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def _candidate(group: pd.DataFrame, candidate: tuple[str, str]) -> pd.DataFrame:
    return group[(group["method"] == candidate[0]) & (group["triplet"] == candidate[1])].copy()


def _blocks(group: pd.DataFrame) -> list[pd.DataFrame]:
    keys = ["ticker", "target_date"]
    return [block.copy() for _, block in group.groupby(keys, sort=False)]


def _resample_blocks(blocks: list[pd.DataFrame], rng: np.random.Generator) -> pd.DataFrame:
    indices = rng.integers(0, len(blocks), size=len(blocks))
    return pd.concat([blocks[index] for index in indices], ignore_index=True)


def _ci_row(keys: tuple, values: list[float], metric: str) -> dict:
    return {
        "bucket_size": keys[0],
        "target": keys[1],
        "method": keys[2],
        "triplet": keys[3],
        **_ci_values(values, metric),
    }


def _ci_values(values: list[float], metric: str) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {metric: np.nan, f"{metric}_ci_low": np.nan, f"{metric}_ci_high": np.nan}
    return {
        metric: float(np.mean(values)),
        f"{metric}_ci_low": float(np.quantile(values, 0.025)),
        f"{metric}_ci_high": float(np.quantile(values, 0.975)),
    }


def _dm_stat(diff: np.ndarray, lags: int) -> tuple[float, float]:
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    if n < 2:
        return np.nan, np.nan
    centered = diff - np.mean(diff)
    gamma0 = float(np.mean(centered * centered))
    var = gamma0
    for lag in range(1, min(lags, n - 1) + 1):
        gamma = float(np.mean(centered[lag:] * centered[:-lag]))
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * gamma
    if var <= 0:
        return 0.0, 1.0
    stat = float(np.mean(diff) / sqrt(var / n))
    p_value = float(erfc(abs(stat) / sqrt(2.0)))
    return stat, p_value


def _dm_lags_for_target(target: str) -> int:
    if target == "ret_fwd_10m":
        return 10
    if target == "ret_fwd_5m":
        return 5
    if target in SHORT_HORIZON_TARGETS:
        return 1
    if target in DAILY_TARGETS:
        return 0
    return 0
