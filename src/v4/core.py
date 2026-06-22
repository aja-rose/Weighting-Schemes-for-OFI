from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

SIGNALS = ("trade", "cancel", "submit")
SHORT_HORIZON_TARGETS = (
    "ret_fwd_60s",
    "ret_fwd_5m",
    "ret_fwd_10m",
    "ret_same_60s",
    # 5-minute intraday panel
    "ret_same_5m",
    "ret_fwd_5m_bkt",
    "ret_fwd_15m_bkt",
    # 30-minute intraday panel
    "ret_same_30m",
    "ret_fwd_30m_bkt",
)
DAILY_TARGETS = ("clop", "tm_opcl", "clcl")
# Same-day open->close return paired with same-day OFI (descriptive/explanatory,
# NOT a tradeable forecast). Added to the daily-aggregation panels.
DAILY_CONTEMP_TARGETS = ("opcl_same",)
# Every contemporaneous (same-period) target across all horizons. Used by the
# reporting layer to separate explanatory R^2 from predictive R^2.
CONTEMP_TARGETS = ("ret_same_60s", "ret_same_5m", "ret_same_30m", "opcl_same")
TARGETS = SHORT_HORIZON_TARGETS + DAILY_TARGETS + DAILY_CONTEMP_TARGETS
PRIMARY_TARGET = "ret_fwd_60s"
CANDIDATE_BUDGET = 10
TRADE_FIXED_FAMILY = "level1"
FAMILIES = ("equal", "exponential", "pca", "pls", "ridge")
SIGNED_FAMILIES = frozenset(("pca", "pls", "ridge"))


@dataclass(frozen=True)
class SchemePair:
    cancel: str
    submit: str

    def __post_init__(self) -> None:
        for family in (self.cancel, self.submit):
            if family not in FAMILIES:
                raise ValueError(f"Unsupported weighting family: {family}")

    @property
    def trade(self) -> str:
        return TRADE_FIXED_FAMILY

    @property
    def key(self) -> str:
        return f"trade_l1|{self.cancel}|{self.submit}"

    def as_dict(self) -> dict[str, str]:
        return {
            "trade": TRADE_FIXED_FAMILY,
            "cancel": self.cancel,
            "submit": self.submit,
        }


@dataclass
class DailyPanel:
    frame: pd.DataFrame
    levels: dict[str, np.ndarray]
    bucket_size: str

    def __post_init__(self) -> None:
        for column in ("ticker", "split"):
            if column in self.frame.columns:
                self.frame[column] = self.frame[column].astype(str).astype(object)
        n = len(self.frame)
        if set(self.levels) != set(SIGNALS):
            raise ValueError(f"Panel levels must contain exactly {list(SIGNALS)}")
        if any(values.shape != (n, 10) for values in self.levels.values()):
            raise ValueError("Each signal level matrix must have shape (n_rows, 10)")
        present_targets = [target for target in TARGETS if target in self.frame.columns]
        if not present_targets:
            raise ValueError("Daily panel must contain at least one recognized target")
        required = {"ticker", "date", "target_date", "split", "entry_spread", "exit_spread"}
        for target in present_targets:
            required.update((f"entry_{target}", f"exit_{target}"))
        missing = required.difference(self.frame.columns)
        if missing:
            raise ValueError(f"Daily panel missing columns: {sorted(missing)}")

    def subset(self, split: str) -> "DailyPanel":
        mask = self.frame["split"].to_numpy() == split
        return DailyPanel(
            frame=self.frame.loc[mask].reset_index(drop=True),
            levels={signal: values[mask] for signal, values in self.levels.items()},
            bucket_size=self.bucket_size,
        )


class TestVault:
    """Prevents test observations from being read before all choices are frozen."""

    __test__ = False

    def __init__(self, panel: DailyPanel):
        self._panel = panel
        self._frozen = False
        self.access_log: list[dict] = []

    def freeze(self, frozen_ids: Iterable[str]) -> None:
        ids = sorted(set(frozen_ids))
        if not ids:
            raise ValueError("Cannot open test vault without frozen specifications")
        self._frozen = True
        self.access_log.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": "freeze",
            "frozen_ids": ids,
        })

    def open_test(self, purpose: str) -> DailyPanel:
        if not self._frozen:
            raise RuntimeError("Test data requested before model and threshold freeze")
        self.access_log.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event": "test_access",
            "purpose": purpose,
        })
        return self._panel.subset("test")


def level1_trade_weight() -> np.ndarray:
    weight = np.zeros(10, dtype=float)
    weight[0] = 1.0
    return weight


def validate_scheme_pair(
    pair: SchemePair,
    seen: set[str],
    weights: dict[str, np.ndarray] | None = None,
) -> tuple[bool, str]:
    if pair.key in seen:
        return False, "duplicate scheme pair"
    if weights is None:
        return True, "OK"
    trade = weights.get("trade")
    if trade is None or trade.shape != (10,) or not np.allclose(trade, level1_trade_weight()):
        return False, "trade weights must be exactly fixed level 1"
    for signal, family in (("cancel", pair.cancel), ("submit", pair.submit)):
        w = weights[signal]
        if w.shape != (10,):
            return False, f"{signal} output shape is {w.shape}, expected (10,)"
        if not np.all(np.isfinite(w)):
            return False, f"{signal} weights contain non-finite values"
        if np.sum(np.abs(w)) <= 0:
            return False, f"{signal} weights have zero norm"
        if family not in SIGNED_FAMILIES:
            if np.any(w < -1e-12):
                return False, f"{signal} interpretable weights are negative"
            if not np.isclose(w.sum(), 1.0, atol=1e-8):
                return False, f"{signal} interpretable weights do not sum to one"
        elif not np.isclose(np.sum(np.abs(w)), 1.0, atol=1e-8):
            return False, f"{signal} signed weights do not have unit L1 norm"
    return True, "OK"


def fit_weight(
    family: str,
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict]:
    valid = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    x_fit, y_fit = x[valid], y[valid]
    if len(y_fit) < 10:
        raise ValueError("Insufficient training observations for weighting fit")

    if family == "equal":
        return np.full(10, 0.1), {}

    if family == "exponential":
        best = None
        split = max(5, int(len(y_fit) * 0.8))
        split = min(split, len(y_fit) - 3)
        for lam in (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5):
            raw = np.exp(-lam * np.arange(10))
            w = raw / raw.sum()
            train_signal = x_fit[:split] @ w
            design = np.column_stack((np.ones(split), train_signal))
            beta = np.linalg.lstsq(design, y_fit[:split], rcond=None)[0]
            pred = beta[0] + beta[1] * (x_fit[split:] @ w)
            loss = float(np.mean((y_fit[split:] - pred) ** 2))
            if best is None or loss < best[0]:
                best = (loss, lam, w)
        return best[2], {"lambda": best[1]}

    if family == "pca":
        model = PCA(n_components=1, random_state=seed).fit(x_fit)
        w = model.components_[0].copy()
        if np.corrcoef(x_fit @ w, y_fit)[0, 1] < 0:
            w = -w
        return _l1_normalize(w), {
            "explained_variance_ratio": float(model.explained_variance_ratio_[0])
        }

    if family == "pls":
        model = PLSRegression(n_components=1, scale=False).fit(x_fit, y_fit)
        return _l1_normalize(model.coef_.reshape(-1)), {"n_components": 1}

    if family == "ridge":
        best = None
        split = max(5, int(len(y_fit) * 0.8))
        split = min(split, len(y_fit) - 3)
        for alpha in (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0):
            model = Ridge(alpha=alpha).fit(x_fit[:split], y_fit[:split])
            loss = float(np.mean((y_fit[split:] - model.predict(x_fit[split:])) ** 2))
            if best is None or loss < best[0]:
                best = (loss, alpha)
        model = Ridge(alpha=best[1]).fit(x_fit, y_fit)
        return _l1_normalize(model.coef_), {"alpha": best[1]}

    raise ValueError(f"Unsupported weighting family: {family}")


def _l1_normalize(values: np.ndarray) -> np.ndarray:
    total = float(np.sum(np.abs(values)))
    if total <= 1e-15:
        return np.full(10, 0.1)
    return np.asarray(values, dtype=float) / total


def fit_scheme_pair(
    pair: SchemePair,
    train: DailyPanel,
    target: str,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    y = train.frame[target].to_numpy(dtype=float)
    weights = {"trade": level1_trade_weight()}
    metadata = {"trade": {"family": TRADE_FIXED_FAMILY, "fixed": True}}
    for offset, signal in enumerate(("cancel", "submit"), start=1):
        family = getattr(pair, signal)
        weights[signal], metadata[signal] = fit_weight(
            family, train.levels[signal], y, seed + offset
        )
    passed, reason = validate_scheme_pair(pair, set(), weights)
    if not passed:
        raise ValueError(reason)
    return weights, metadata


def build_signals(panel: DailyPanel, weights: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([
        panel.levels[signal] @ weights[signal] for signal in SIGNALS
    ])


def fit_second_stage(
    panel: DailyPanel,
    target: str,
    signals: np.ndarray,
    included: tuple[str, ...] = SIGNALS,
) -> tuple[np.ndarray, list[str]]:
    ticker_values = panel.frame["ticker"].to_numpy(dtype=object, copy=False)
    tickers = sorted(pd.unique(ticker_values))
    columns = ["intercept", *included]
    x_parts = [np.ones(len(panel.frame))]
    for signal in included:
        x_parts.append(signals[:, SIGNALS.index(signal)])
    for ticker in tickers[1:]:
        columns.append(f"fe_{ticker}")
        x_parts.append((ticker_values == ticker).astype(float))
    x = np.column_stack(x_parts)
    y = panel.frame[target].to_numpy(dtype=float)
    valid = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    beta = np.linalg.lstsq(x[valid], y[valid], rcond=None)[0]
    return beta, columns


def predict_second_stage(
    panel: DailyPanel,
    signals: np.ndarray,
    beta: np.ndarray,
    columns: list[str],
) -> np.ndarray:
    values = []
    tickers = panel.frame["ticker"].to_numpy(dtype=object, copy=False)
    for column in columns:
        if column == "intercept":
            values.append(np.ones(len(panel.frame)))
        elif column in SIGNALS:
            values.append(signals[:, SIGNALS.index(column)])
        elif column.startswith("fe_"):
            values.append((tickers == column[3:]).astype(float))
        else:
            raise ValueError(f"Unknown model column: {column}")
    return np.column_stack(values) @ beta


def oos_r2(
    actual: np.ndarray,
    predicted: np.ndarray,
    benchmark_mean: float | np.ndarray,
) -> float:
    valid = np.isfinite(actual) & np.isfinite(predicted)
    benchmark = np.asarray(benchmark_mean)
    if benchmark.ndim:
        valid &= np.isfinite(benchmark)
    if not np.any(valid):
        return np.nan
    numerator = np.sum((actual[valid] - predicted[valid]) ** 2)
    benchmark_valid = benchmark[valid] if benchmark.ndim else benchmark
    denominator = np.sum((actual[valid] - benchmark_valid) ** 2)
    return float(1.0 - numerator / denominator) if denominator > 0 else np.nan


def score_by_ticker(
    panel: DailyPanel,
    target: str,
    predictions: np.ndarray,
    train_means: dict[str, float],
) -> dict[str, float]:
    scores = {}
    ticker_values = panel.frame["ticker"].to_numpy(dtype=object, copy=False)
    actual = panel.frame[target].to_numpy(dtype=float)
    for ticker in sorted(pd.unique(ticker_values)):
        mask = ticker_values == ticker
        scores[ticker] = oos_r2(
            actual[mask],
            predictions[mask],
            train_means[ticker],
        )
    return scores
