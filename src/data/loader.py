from __future__ import annotations

import io
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import py7zr

from ..config import N_LEVELS, MARKET_OPEN_SEC


@dataclass
class RawDay:
    date: str
    ticker: str
    timestamps: np.ndarray     # (n_events,)
    event_types: np.ndarray    # (n_events,)
    order_ids: np.ndarray      # (n_events,)
    sizes: np.ndarray          # (n_events,)
    prices: np.ndarray         # (n_events,) price * 10000
    directions: np.ndarray     # (n_events,) 1=bid/buy, -1=ask/sell
    ask_prices: np.ndarray     # (n_events, K)
    ask_sizes: np.ndarray      # (n_events, K)
    bid_prices: np.ndarray     # (n_events, K)
    bid_sizes: np.ndarray      # (n_events, K)


def _parse_csvs(msg_buf: io.BytesIO, book_buf: io.BytesIO,
                ticker: str, date_str: str,
                n_levels: int = N_LEVELS) -> RawDay:
    """Build a RawDay from in-memory message and orderbook CSV buffers."""
    msg = np.loadtxt(msg_buf, delimiter=",", usecols=range(6))
    book = np.loadtxt(book_buf, delimiter=",")

    if msg.shape[0] != book.shape[0]:
        raise ValueError(
            f"Row count mismatch: message={msg.shape[0]}, orderbook={book.shape[0]}"
        )

    timestamps = msg[:, 0]
    event_types = msg[:, 1].astype(np.int32)
    order_ids = msg[:, 2].astype(np.int64)
    sizes = msg[:, 3].astype(np.int32)
    prices = msg[:, 4].astype(np.int64)
    directions = msg[:, 5].astype(np.int32)

    ask_prices = np.zeros((len(book), n_levels), dtype=np.int64)
    ask_sizes = np.zeros((len(book), n_levels), dtype=np.int32)
    bid_prices = np.zeros((len(book), n_levels), dtype=np.int64)
    bid_sizes = np.zeros((len(book), n_levels), dtype=np.int32)

    for k in range(n_levels):
        base = k * 4
        ask_prices[:, k] = book[:, base].astype(np.int64)
        ask_sizes[:, k] = book[:, base + 1].astype(np.int32)
        bid_prices[:, k] = book[:, base + 2].astype(np.int64)
        bid_sizes[:, k] = book[:, base + 3].astype(np.int32)

    return RawDay(
        date=date_str, ticker=ticker,
        timestamps=timestamps, event_types=event_types,
        order_ids=order_ids, sizes=sizes, prices=prices,
        directions=directions,
        ask_prices=ask_prices, ask_sizes=ask_sizes,
        bid_prices=bid_prices, bid_sizes=bid_sizes,
    )


def load_lobster_day(msg_path: str, book_path: str,
                     n_levels: int = N_LEVELS) -> RawDay:
    """Parse one LOBSTER message + orderbook CSV pair into a RawDay."""
    fname = Path(msg_path).name
    m = re.match(r"^([A-Z]+)_(\d{4}-\d{2}-\d{2})_", fname)
    ticker = m.group(1) if m else "UNKNOWN"
    date_str = m.group(2) if m else "0000-00-00"

    with open(msg_path, "rb") as f:
        msg_buf = io.BytesIO(f.read())
    with open(book_path, "rb") as f:
        book_buf = io.BytesIO(f.read())

    return _parse_csvs(msg_buf, book_buf, ticker, date_str, n_levels)


_MSG_PATTERN = re.compile(
    r"^([A-Z]+)_(\d{4}-\d{2}-\d{2})_(\d+)_(\d+)_message_(\d+)\.csv$"
)


def load_lobster_day_7z(archive_path: str, ticker: str, date_str: str,
                        n_levels: int = N_LEVELS,
                        archive_names: list[str] | None = None) -> RawDay:
    """Extract and parse message + orderbook CSVs from a .7z archive."""
    names = archive_names if archive_names is not None else _archive_names(archive_path)
    msg_name = book_name = None
    for name in names:
        basename = Path(name).name
        if "_message_" in basename and basename.endswith(".csv"):
            msg_name = name
        elif "_orderbook_" in basename and basename.endswith(".csv"):
            book_name = name

    if msg_name is None or book_name is None:
        raise FileNotFoundError(
            f"Archive {archive_path} missing message or orderbook CSV"
        )

    msg_buf, book_buf = _extract_archive_members(archive_path, [msg_name, book_name])
    return _parse_csvs(msg_buf, book_buf, ticker, date_str, n_levels)


def discover_trading_days(data_dir: str,
                          ticker: str = None) -> list[tuple[str, str, str]]:
    """
    Scan directory for LOBSTER message/orderbook CSV pairs.
    Returns sorted list of (date_str, msg_path, book_path).
    """
    data_path = Path(data_dir)
    days: dict[str, tuple[str, str, str]] = {}

    for f in sorted(data_path.iterdir()):
        m = _MSG_PATTERN.match(f.name)
        if not m:
            continue
        tk, date_str = m.group(1), m.group(2)
        if ticker and tk != ticker:
            continue
        ts_start, ts_end, levels = m.group(3), m.group(4), m.group(5)
        book_name = f"{tk}_{date_str}_{ts_start}_{ts_end}_orderbook_{levels}.csv"
        book_path = data_path / book_name
        if book_path.exists():
            days[date_str] = (date_str, str(f), str(book_path))

    return [days[d] for d in sorted(days)]


_DATE_DIR_PATTERN = re.compile(r"^\d{8}$")


def _resolve_archive_root(data_dir: str | Path) -> Path:
    data_path = Path(data_dir)
    nested = data_path / "data" / "lobster"
    if nested.exists():
        return nested
    return data_path


def _archive_names(archive_path: str | Path) -> list[str]:
    with py7zr.SevenZipFile(archive_path, "r") as z:
        return list(z.getnames())


def _extract_archive_members(
    archive_path: str | Path,
    member_names: list[str],
) -> list[io.BytesIO]:
    with tempfile.TemporaryDirectory() as temp_dir:
        with py7zr.SevenZipFile(archive_path, "r") as z:
            z.extract(path=temp_dir, targets=member_names)
        buffers = []
        for name in member_names:
            extracted = Path(temp_dir) / name
            with open(extracted, "rb") as f:
                buffers.append(io.BytesIO(f.read()))
        return buffers


def discover_trading_days_7z(
    data_dir: str, ticker: str = None,
) -> list[tuple[str, str]]:
    """
    Scan a YEAR/YYYYMMDD/TICKER.7z directory tree.
    Returns sorted list of (date_str, archive_path).
    """
    data_path = _resolve_archive_root(data_dir)
    days: dict[str, tuple[str, str]] = {}
    if not data_path.exists():
        return []

    for year_dir in sorted(data_path.iterdir()):
        if not year_dir.is_dir():
            continue
        for day_dir in sorted(year_dir.iterdir()):
            if not day_dir.is_dir() or not _DATE_DIR_PATTERN.match(day_dir.name):
                continue
            date_str = f"{day_dir.name[:4]}-{day_dir.name[4:6]}-{day_dir.name[6:8]}"
            for archive in sorted(day_dir.iterdir()):
                if not archive.name.endswith(".7z"):
                    continue
                tk = archive.stem
                if ticker and tk != ticker:
                    continue
                days[f"{tk}_{date_str}"] = (date_str, str(archive))

    result = sorted(days.values(), key=lambda x: x[0])
    return result


def discover_message0_days_7z(
    data_dir: str,
    ticker: str | None = None,
) -> list[tuple[str, str, str]]:
    """
    Return sorted (ticker, date_str, archive_path) for message-only archive layout.

    For efficiency this trusts the YEAR/YYYYMMDD/TICKER.7z layout and validates
    archive contents when each day is loaded.
    """
    data_path = _resolve_archive_root(data_dir)
    days: list[tuple[str, str, str]] = []
    if not data_path.exists():
        return days

    for year_dir in sorted(data_path.iterdir()):
        if not year_dir.is_dir():
            continue
        for day_dir in sorted(year_dir.iterdir()):
            if not day_dir.is_dir() or not _DATE_DIR_PATTERN.match(day_dir.name):
                continue
            date_str = f"{day_dir.name[:4]}-{day_dir.name[4:6]}-{day_dir.name[6:8]}"
            for archive in sorted(day_dir.iterdir()):
                if archive.suffix != ".7z":
                    continue
                tk = archive.stem
                if ticker and tk != ticker:
                    continue
                days.append((tk, date_str, str(archive)))
    return sorted(days, key=lambda item: (item[0], item[1], item[2]))


def load_reconstructed_lobster_day_7z(
    archive_path: str,
    ticker: str,
    date_str: str,
    n_levels: int = N_LEVELS,
    tick_size: float = 0.01,
    cache_dir: str | Path | None = "results/reconstructed_cache",
    rebuild_cache: bool = False,
    archive_names: list[str] | None = None,
) -> RawDay:
    """Extract message_0 to a temp path, reconstruct top-N book, return RawDay."""
    names = archive_names if archive_names is not None else _archive_names(archive_path)
    message_names = [
        name for name in names
        if Path(name).name.endswith("_message_0.csv")
    ]
    if not message_names:
        raise FileNotFoundError(f"Archive {archive_path} missing message_0 CSV")
    message_name = message_names[0]

    from .reconstruct import (
        _cache_path,
        load_raw_day_cache,
        reconstruct_raw_day_from_message_cached,
    )

    if cache_dir and not rebuild_cache:
        cache_file = _cache_path(cache_dir, ticker, date_str)
        if cache_file.exists():
            raw, _ = load_raw_day_cache(cache_file)
            return raw

    with tempfile.TemporaryDirectory() as temp_dir:
        with py7zr.SevenZipFile(archive_path, "r") as z:
            z.extract(path=temp_dir, targets=[message_name])
        msg_path = Path(temp_dir) / message_name
        return reconstruct_raw_day_from_message_cached(
            str(msg_path),
            ticker=ticker,
            date_str=date_str,
            cache_dir=cache_dir,
            rebuild_cache=rebuild_cache,
            source_archive=str(archive_path),
            source_message_name=Path(message_name).name,
            n_levels=n_levels,
            tick_size=tick_size,
        )


def load_lobster_or_reconstructed_day_7z(
    archive_path: str,
    ticker: str,
    date_str: str,
    n_levels: int = N_LEVELS,
    tick_size: float = 0.01,
    cache_dir: str | Path | None = "results/reconstructed_cache",
    rebuild_cache: bool = False,
) -> RawDay:
    """Prefer official orderbook if present; otherwise reconstruct from message_0."""
    if cache_dir and not rebuild_cache:
        from .reconstruct import _cache_path, load_raw_day_cache

        cache_file = _cache_path(cache_dir, ticker, date_str)
        if cache_file.exists():
            raw, _ = load_raw_day_cache(cache_file)
            return raw

    names = _archive_names(archive_path)
    has_orderbook = any(
        "_orderbook_" in Path(name).name and Path(name).name.endswith(".csv")
        for name in names
    )
    if has_orderbook:
        return load_lobster_day_7z(
            archive_path, ticker, date_str, n_levels, archive_names=names
        )
    has_message0 = any(Path(name).name.endswith("_message_0.csv") for name in names)
    if has_message0:
        return load_reconstructed_lobster_day_7z(
            archive_path,
            ticker,
            date_str,
            n_levels=n_levels,
            tick_size=tick_size,
            cache_dir=cache_dir,
            rebuild_cache=rebuild_cache,
            archive_names=names,
        )
    raise FileNotFoundError(
        f"Archive {archive_path} contains neither orderbook CSV nor message_0 CSV"
    )


def load_all_days(data_dir: str, ticker: str = None,
                  n_levels: int = N_LEVELS) -> list[RawDay]:
    """Discover and load all trading days in a LOBSTER directory."""
    trading_days = discover_trading_days(data_dir, ticker)
    return [
        load_lobster_day(msg, book, n_levels)
        for _, msg, book in trading_days
    ]


def load_all_days_7z(data_dir: str, ticker: str,
                     n_levels: int = N_LEVELS) -> list[RawDay]:
    """Discover and load all trading days from .7z archives."""
    trading_days = discover_trading_days_7z(data_dir, ticker)
    return [
        load_lobster_or_reconstructed_day_7z(archive, ticker, date_str, n_levels)
        for date_str, archive in trading_days
    ]
