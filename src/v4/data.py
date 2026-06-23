from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.bucket import bucket_day, bucket_day_daily
from ..data.decompose import decompose_day
from ..data.loader import (
    discover_trading_days,
    discover_trading_days_7z,
    load_lobster_day,
    load_lobster_or_reconstructed_day_7z,
)
from ..data.sanity import combined_sanity_row, write_sanity_reports
from .core import (
    DAILY_CONTEMP_TARGETS,
    DAILY_TARGETS,
    SHORT_HORIZON_TARGETS,
    DailyPanel,
    SIGNALS,
)

# Per-bucket intraday target specs. Each intraday panel emits one contemporaneous
# (same-bucket) target and one or more forward (n-buckets-ahead) targets, measured
# in that bucket's native units. Forward horizons are in *bucket counts*.
INTRADAY_TARGET_SPECS = {
    "1min": {
        "contemp": "ret_same_60s",
        "forward": {"ret_fwd_60s": 1, "ret_fwd_5m": 5, "ret_fwd_10m": 10},
    },
    "5min_intraday": {
        "contemp": "ret_same_5m",
        "forward": {"ret_fwd_5m_bkt": 1, "ret_fwd_15m_bkt": 3},
    },
    "30min_intraday": {
        "contemp": "ret_same_30m",
        "forward": {"ret_fwd_30m_bkt": 1},
    },
}
# Daily-aggregation buckets keep the existing horse-race (next-day targets + the
# new opcl_same contemp). Intraday buckets get per-bucket contemp+forward targets.
BUCKETS = ("1min", "5min", "30min", "1d", "5min_intraday", "30min_intraday")
BUCKET_MINUTES = {
    "1min": 1, "5min": 5, "30min": 30, "1d": None,
    "5min_intraday": 5, "30min_intraday": 30,
}
INTRADAY_TARGET_BUCKETS = frozenset(INTRADAY_TARGET_SPECS)
CACHE_SCHEMA_VERSION = 6
RAW_TRADE_DEPTH_AUDIT_FILE = "trade_depth_raw_audit.csv"
SPLIT_POLICY = "strict_calendar_target_date"
SPLIT_BASIS = "target_date"
SPLIT_RATIOS = (0.6, 0.2, 0.2)


def build_or_load_panels(
    data_dirs: dict[str, str],
    cache_dir: str | Path,
    rebuild: bool = False,
    verbose: bool = True,
    only_buckets: tuple[str, ...] | None = None,
) -> dict[str, DailyPanel]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    panel_files = {bucket: cache_path / f"panel_{bucket}.npz" for bucket in BUCKETS}
    raw_audit_file = cache_path / RAW_TRADE_DEPTH_AUDIT_FILE
    cache_current = _cache_is_current(cache_path, data_dirs)
    if (
        not rebuild
        and cache_current
        and all(path.exists() for path in panel_files.values())
        and raw_audit_file.exists()
    ):
        load_buckets = only_buckets if only_buckets is not None else BUCKETS
        return {
            bucket: load_panel(panel_files[bucket])
            for bucket in load_buckets
            if bucket in panel_files
        }
    if verbose and not rebuild and all(path.exists() for path in panel_files.values()):
        print("Ignoring stale V4 cache; rebuilding with strict calendar split")

    raw_by_ticker = {}
    sanity_rows = []
    for ticker, data_dir in sorted(data_dirs.items()):
        if verbose:
            print(f"Building V4 feature cache for {ticker}")
        ticker_days, ticker_sanity = _process_ticker(
            ticker, data_dir, verbose, rebuild_cache=rebuild
        )
        raw_by_ticker[ticker] = ticker_days
        sanity_rows.extend(ticker_sanity)

    write_sanity_reports(sanity_rows)
    raw_trade_depth_audit(raw_by_ticker).to_csv(raw_audit_file, index=False)
    split_cutoffs = _calendar_split_cutoffs(raw_by_ticker)
    if verbose:
        train_end, val_end = split_cutoffs
        print(
            "V4 strict calendar split: "
            f"train target_date <= {train_end}, "
            f"validation target_date <= {val_end}, test after {val_end}"
        )

    panels = {}
    for bucket in BUCKETS:
        ticker_panels = [
            _standardize_and_align(
                ticker, raw_by_ticker[ticker][bucket], bucket, split_cutoffs
            )
            for ticker in sorted(raw_by_ticker)
        ]
        panels[bucket] = _concat_panels(ticker_panels, bucket)
        save_panel(panels[bucket], panel_files[bucket])

    manifest = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "tickers": sorted(data_dirs),
        "buckets": list(BUCKETS),
        "split_policy": SPLIT_POLICY,
        "split_basis": SPLIT_BASIS,
        "split_ratios": list(SPLIT_RATIOS),
        "train_end": split_cutoffs[0],
        "val_end": split_cutoffs[1],
        "standardization": (
            "training-only mean/std by ticker, bucket size, signal type, and level"
        ),
        "aggregation": (
            "1min current-bucket rows for short-horizon targets; other buckets "
            "standardize intraday buckets and sum to stock-day"
        ),
        "short_horizon_sample_policy": (
            "common row intersection using the longest configured short-horizon "
            "forward target"
        ),
    }
    (cache_path / "cache_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="ascii"
    )
    return panels


def _cache_is_current(cache_path: Path, data_dirs: dict[str, str]) -> bool:
    manifest_path = cache_path / "cache_manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="ascii"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        manifest.get("cache_schema_version") == CACHE_SCHEMA_VERSION
        and manifest.get("split_policy") == SPLIT_POLICY
        and manifest.get("split_basis") == SPLIT_BASIS
        and tuple(manifest.get("split_ratios", ())) == SPLIT_RATIOS
        and manifest.get("tickers") == sorted(data_dirs)
        and manifest.get("buckets") == list(BUCKETS)
    )


def _process_ticker(
    ticker: str,
    data_dir: str,
    verbose: bool,
    rebuild_cache: bool = False,
) -> tuple[dict[str, list[dict]], list[dict]]:
    use_7z = _is_7z_layout(data_dir)
    discovered = (
        discover_trading_days_7z(data_dir, ticker=ticker)
        if use_7z
        else discover_trading_days(data_dir, ticker=ticker)
    )
    if len(discovered) < 2:
        raise ValueError(f"{ticker}: expected at least 2 trading days, found {len(discovered)}")
    if verbose and len(discovered) != 252:
        print(f"  {ticker}: found {len(discovered)} trading days")
    result = {bucket: [] for bucket in BUCKETS}
    sanity_rows = []

    for index, day in enumerate(discovered, start=1):
        if use_7z:
            date, archive_path = day
            raw = load_lobster_or_reconstructed_day_7z(
                archive_path,
                ticker,
                date,
                rebuild_cache=rebuild_cache,
            )
        else:
            date, message_path, book_path = day
            raw = load_lobster_day(message_path, book_path)
        decomposed = decompose_day(raw)
        sanity_rows.append(combined_sanity_row(raw, decomposed))
        for bucket in BUCKETS:
            minutes = BUCKET_MINUTES[bucket]
            binned = (
                bucket_day_daily(decomposed)
                if minutes is None
                else bucket_day(decomposed, minutes)
            )
            result[bucket].append({
                "date": date,
                "bucket_start_sec": binned.bucket_start_sec,
                "open_price": binned.open_price,
                "close_price": binned.close_price,
                "spread_avg": binned.spread_avg,
                "trade": binned.trade_ofi,
                "cancel": binned.cancel_ofi,
                "submit": binned.submit_ofi,
                "open": _first_finite(binned.open_price),
                "close": _last_finite(binned.close_price),
                "spread": _finite_mean(binned.spread_avg),
            })
        if verbose and (index % 25 == 0 or index == len(discovered)):
            print(f"  {ticker}: {index}/{len(discovered)} days")
    return result, sanity_rows


def raw_trade_depth_audit(raw_by_ticker: dict[str, dict[str, list[dict]]]) -> pd.DataFrame:
    rows = []
    for ticker, buckets in sorted(raw_by_ticker.items()):
        for bucket, days in sorted(buckets.items()):
            for day in days:
                trade = np.asarray(day["trade"], dtype=float)
                deeper_abs = np.abs(trade[:, 1:])
                level1_abs = np.abs(trade[:, 0])
                all_abs = np.abs(trade)
                affected = np.any(deeper_abs > 1e-12, axis=1)
                rows.append({
                    "bucket_size": bucket,
                    "ticker": ticker,
                    "date": day["date"],
                    "bucket_count": int(len(trade)),
                    "affected_bucket_count": int(np.sum(affected)),
                    "max_abs_deeper_level_trade_ofi": (
                        float(np.max(deeper_abs)) if deeper_abs.size else 0.0
                    ),
                    "sum_abs_level1_trade_ofi": float(np.sum(level1_abs)),
                    "sum_abs_deeper_level_trade_ofi": float(np.sum(deeper_abs)),
                    "share_deeper_level_trade_ofi": (
                        float(np.sum(deeper_abs) / np.sum(all_abs))
                        if np.sum(all_abs) > 0 else 0.0
                    ),
                    "warning": bool(np.any(affected)),
                    "audit_note": (
                        "raw bucket OFI before standardization; diagnostic warning "
                        "only; deeper-level trade OFI is not a weighting candidate"
                    ),
                })
    return pd.DataFrame(rows)


def load_raw_trade_depth_audit(cache_dir: str | Path) -> pd.DataFrame:
    path = Path(cache_dir) / RAW_TRADE_DEPTH_AUDIT_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Raw trade-depth audit not found at {path}; rebuild the V4 cache"
        )
    return pd.read_csv(path)


def _is_7z_layout(data_dir: str) -> bool:
    data_path = Path(data_dir)
    nested = data_path / "data" / "lobster"
    if nested.exists():
        data_path = nested
    if not data_path.exists():
        return False
    return any(
        child.is_dir() and child.name.isdigit() and len(child.name) == 4
        for child in data_path.iterdir()
    )


def _first_finite(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(finite[0]) if len(finite) else np.nan


def _last_finite(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(finite[-1]) if len(finite) else np.nan


def _finite_mean(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if len(finite) else np.nan


def _day_open(day: dict) -> float:
    return _first_finite(day.get("open_price", np.array([day.get("open", np.nan)])))


def _day_close(day: dict) -> float:
    return _last_finite(day.get("close_price", np.array([day.get("close", np.nan)])))


def _day_spread(day: dict) -> float:
    return _finite_mean(day.get("spread_avg", np.array([day.get("spread", np.nan)])))


def _valid_price_rows(frame: pd.DataFrame, targets: tuple[str, ...]) -> np.ndarray:
    valid = np.ones(len(frame), dtype=bool)
    for column in ("entry_spread", "exit_spread"):
        valid &= np.isfinite(frame[column].to_numpy(dtype=float))
        valid &= frame[column].to_numpy(dtype=float) >= 0
    for target in targets:
        if target not in frame.columns:
            continue
        for column in (target, f"entry_{target}", f"exit_{target}"):
            values = frame[column].to_numpy(dtype=float)
            valid &= np.isfinite(values)
            if column != target:
                valid &= values > 0
        for column in (f"entry_spread_{target}", f"exit_spread_{target}"):
            if column in frame.columns:
                values = frame[column].to_numpy(dtype=float)
                valid &= np.isfinite(values)
                valid &= values >= 0
    return valid


def _standardize_and_align(
    ticker: str,
    days: list[dict],
    bucket_size: str,
    split_cutoffs: tuple[str, str] | None = None,
) -> DailyPanel:
    if bucket_size in INTRADAY_TARGET_BUCKETS:
        return _standardize_and_align_intraday(ticker, days, bucket_size, split_cutoffs)

    dates = np.array([day["date"] for day in days])
    target_dates = dates[1:]
    if split_cutoffs is None:
        split_cutoffs = _cutoffs_from_target_dates(sorted(set(target_dates)))
    split_labels = _split_labels_for_target_dates(target_dates, split_cutoffs)
    train_indices = np.where(split_labels == "train")[0]

    daily_levels = {}
    for signal in SIGNALS:
        train_buckets = np.concatenate(
            [days[index][signal] for index in train_indices], axis=0
        )
        mean = np.mean(train_buckets, axis=0)
        std = np.std(train_buckets, axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        daily_levels[signal] = np.vstack([
            np.sum((day[signal] - mean) / std, axis=0) for day in days
        ])

    opens = np.array([_day_open(day) for day in days], dtype=float)
    closes = np.array([_day_close(day) for day in days], dtype=float)
    spreads = np.array([_day_spread(day) for day in days], dtype=float)

    frame = pd.DataFrame({
        "ticker": ticker,
        "date": dates[:-1],
        "target_date": dates[1:],
        "split": split_labels,
        "clop": opens[1:] / closes[:-1] - 1.0,
        "tm_opcl": closes[1:] / opens[1:] - 1.0,
        "clcl": closes[1:] / closes[:-1] - 1.0,
        # Same-day open->close contemporaneous markout (descriptive, paired with
        # the SAME day's summed OFI). Entry/exit prices are day t's own o/c.
        "opcl_same": closes[:-1] / opens[:-1] - 1.0,
        "entry_clop": closes[:-1],
        "exit_clop": opens[1:],
        "entry_tm_opcl": opens[1:],
        "exit_tm_opcl": closes[1:],
        "entry_clcl": closes[:-1],
        "exit_clcl": closes[1:],
        "entry_opcl_same": opens[:-1],
        "exit_opcl_same": closes[:-1],
        "entry_spread": spreads[:-1],
        "exit_spread": spreads[1:],
    })
    levels = {signal: values[:-1] for signal, values in daily_levels.items()}
    valid = _valid_price_rows(frame, DAILY_TARGETS + DAILY_CONTEMP_TARGETS)
    frame = frame.loc[valid].reset_index(drop=True)
    levels = {signal: values[valid] for signal, values in levels.items()}
    _validate_ticker_splits(ticker, frame["split"].to_numpy())
    return DailyPanel(
        frame=frame,
        levels=levels,
        bucket_size=bucket_size,
    )


def _standardize_and_align_intraday(
    ticker: str,
    days: list[dict],
    bucket_size: str,
    split_cutoffs: tuple[str, str] | None = None,
) -> DailyPanel:
    dates = np.array([day["date"] for day in days])
    if split_cutoffs is None:
        split_cutoffs = _cutoffs_from_target_dates(sorted(set(dates)))
    day_splits = _split_labels_for_target_dates(dates, split_cutoffs)
    train_indices = np.where(day_splits == "train")[0]

    means = {}
    stds = {}
    for signal in SIGNALS:
        train_buckets = np.concatenate(
            [days[index][signal] for index in train_indices], axis=0
        )
        means[signal] = np.mean(train_buckets, axis=0)
        std = np.std(train_buckets, axis=0)
        stds[signal] = np.where(std > 1e-12, std, 1.0)

    spec = INTRADAY_TARGET_SPECS[bucket_size]
    contemp_name = spec["contemp"]
    forward_horizons = spec["forward"]
    max_horizon = max(forward_horizons.values())

    frames = []
    level_parts = {signal: [] for signal in SIGNALS}
    for day, split in zip(days, day_splits):
        n = len(day["close_price"])
        if n <= max_horizon:
            continue
        row_count = n - max_horizon
        base = {
            "ticker": ticker,
            "date": np.repeat(day["date"], row_count),
            "target_date": np.repeat(day["date"], row_count),
            "split": np.repeat(split, row_count),
            "bucket_start_sec": day["bucket_start_sec"][:row_count],
            "entry_spread": day["spread_avg"][:row_count],
            "exit_spread": day["spread_avg"][1:1 + row_count],
            # Contemporaneous: (close - open)/open within the SAME bucket.
            contemp_name: (
                day["close_price"][:row_count] / day["open_price"][:row_count] - 1.0
            ),
            f"entry_{contemp_name}": day["open_price"][:row_count],
            f"exit_{contemp_name}": day["close_price"][:row_count],
            f"entry_spread_{contemp_name}": day["spread_avg"][:row_count],
            f"exit_spread_{contemp_name}": day["spread_avg"][:row_count],
        }
        for target, horizon in forward_horizons.items():
            base[target] = (
                day["close_price"][horizon:horizon + row_count]
                / day["close_price"][:row_count]
                - 1.0
            )
            base[f"entry_{target}"] = day["close_price"][:row_count]
            base[f"exit_{target}"] = day["close_price"][horizon:horizon + row_count]
            base[f"entry_spread_{target}"] = day["spread_avg"][:row_count]
            base[f"exit_spread_{target}"] = day["spread_avg"][horizon:horizon + row_count]
        frame = pd.DataFrame(base)
        frames.append(frame)
        for signal in SIGNALS:
            level_parts[signal].append(
                (day[signal][:row_count] - means[signal]) / stds[signal]
            )

    if not frames:
        raise ValueError(f"{ticker}: no intraday rows after alignment")
    frame = pd.concat(frames, ignore_index=True)
    levels = {signal: np.vstack(parts) for signal, parts in level_parts.items()}
    valid = _valid_price_rows(frame, SHORT_HORIZON_TARGETS)
    frame = frame.loc[valid].reset_index(drop=True)
    levels = {signal: values[valid] for signal, values in levels.items()}
    _validate_ticker_splits(ticker, frame["split"].to_numpy())
    return DailyPanel(frame=frame, levels=levels, bucket_size=bucket_size)


def _calendar_split_cutoffs(
    raw_by_ticker: dict[str, dict[str, list[dict]]],
    bucket: str = BUCKETS[0],
) -> tuple[str, str]:
    target_dates = set()
    for ticker_days in raw_by_ticker.values():
        if "1min" in ticker_days:
            for day in ticker_days["1min"]:
                target_dates.add(day["date"])
        if "1d" in ticker_days:
            for day in ticker_days["1d"][1:]:
                target_dates.add(day["date"])
        if "1min" not in ticker_days and "1d" not in ticker_days:
            fallback_bucket = bucket if bucket in ticker_days else next(iter(ticker_days))
            for day in ticker_days[fallback_bucket][1:]:
                target_dates.add(day["date"])
    target_dates = sorted(target_dates)
    return _cutoffs_from_target_dates(target_dates)


def _cutoffs_from_target_dates(target_dates: list[str]) -> tuple[str, str]:
    n_dates = len(target_dates)
    train_index = int(n_dates * SPLIT_RATIOS[0]) - 1
    val_index = int(n_dates * (SPLIT_RATIOS[0] + SPLIT_RATIOS[1])) - 1
    if not (0 <= train_index < val_index < n_dates - 1):
        raise ValueError(
            "Strict calendar split requires enough unique target dates for "
            "nonempty train, validation, and test segments"
        )
    return target_dates[train_index], target_dates[val_index]


def _split_labels_for_target_dates(
    target_dates: np.ndarray,
    split_cutoffs: tuple[str, str],
) -> np.ndarray:
    train_end, val_end = split_cutoffs
    return np.where(
        target_dates <= train_end,
        "train",
        np.where(target_dates <= val_end, "val", "test"),
    )


def _validate_ticker_splits(ticker: str, split_labels: np.ndarray) -> None:
    missing = [
        split for split in ("train", "val", "test")
        if not np.any(split_labels == split)
    ]
    if missing:
        raise ValueError(
            f"{ticker}: strict calendar split produced no "
            f"{', '.join(missing)} rows"
        )


def _concat_panels(panels: list[DailyPanel], bucket_size: str) -> DailyPanel:
    return DailyPanel(
        frame=pd.concat([panel.frame for panel in panels], ignore_index=True),
        levels={
            signal: np.vstack([panel.levels[signal] for panel in panels])
            for signal in SIGNALS
        },
        bucket_size=bucket_size,
    )


def save_panel(panel: DailyPanel, path: str | Path) -> None:
    frame_json = panel.frame.to_json(orient="table", date_format="iso")
    np.savez_compressed(
        path,
        frame_json_bytes=np.frombuffer(frame_json.encode("utf-8"), dtype=np.uint8),
        bucket_size=np.array(panel.bucket_size),
        **{f"levels_{signal}": panel.levels[signal] for signal in SIGNALS},
    )


def load_panel(path: str | Path) -> DailyPanel:
    with np.load(path, allow_pickle=False) as data:
        if "frame_json_bytes" in data.files:
            frame_json = data["frame_json_bytes"].tobytes().decode("utf-8")
        else:
            frame_json = str(data["frame_json"])
        frame = pd.read_json(StringIO(frame_json), orient="table")
        bucket_size = str(data["bucket_size"])
        levels = {signal: data[f"levels_{signal}"] for signal in SIGNALS}
    return DailyPanel(frame=frame, levels=levels, bucket_size=bucket_size)
