from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..config import N_LEVELS
from .loader import RawDay

ASK_MISSING_PRICE = 9_999_999_999
BID_MISSING_PRICE = 0

_EVENT_MAP = {
    1: "submit",
    2: "cancel",
    3: "delete",
    4: "vis_exec",
    5: "hid_exec",
    6: "cross",
    7: "halt",
}
_DIRECTION_MAP = {1: "bid", -1: "ask"}


def _load_reconstructor_classes():
    try:
        from lobster_reconstructor import Order, Orderbook
        import lobster_reconstructor
    except ImportError as exc:
        raise ImportError(
            "lobster-reconstructor is required for message-only LOBSTER_Data "
            "archives. Install it with `python3 -m pip install "
            "lobster-reconstructor`."
        ) from exc
    return Order, Orderbook, getattr(lobster_reconstructor, "__version__", "unknown")


def _read_message_array(msg_path: str | Path) -> np.ndarray:
    msg = np.loadtxt(msg_path, delimiter=",", usecols=range(6))
    if msg.ndim == 1:
        msg = msg.reshape(1, -1)
    return msg


def _snapshot_side(
    side,
    n_levels: int,
    missing_price: int,
) -> tuple[np.ndarray, np.ndarray]:
    prices = np.full(n_levels, missing_price, dtype=np.int64)
    sizes = np.zeros(n_levels, dtype=np.int32)
    for level, price in enumerate(side):
        if level >= n_levels:
            break
        prices[level] = int(price)
        sizes[level] = int(sum(order.size for order in side[price].values()))
    return prices, sizes


def _cache_path(cache_dir: str | Path, ticker: str, date_str: str) -> Path:
    return Path(cache_dir) / ticker / f"{date_str}_rawday.npz"


def load_raw_day_cache(cache_file: str | Path) -> tuple[RawDay, dict[str, Any]]:
    path = Path(cache_file)
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"]))
        raw = RawDay(
            date=str(data["date"]),
            ticker=str(data["ticker"]),
            timestamps=data["timestamps"],
            event_types=data["event_types"],
            order_ids=data["order_ids"],
            sizes=data["sizes"],
            prices=data["prices"],
            directions=data["directions"],
            ask_prices=data["ask_prices"],
            ask_sizes=data["ask_sizes"],
            bid_prices=data["bid_prices"],
            bid_sizes=data["bid_sizes"],
        )
    raw.reconstruction_metadata = metadata
    return raw, metadata


def save_raw_day_cache(
    raw: RawDay,
    cache_file: str | Path,
    metadata: dict[str, Any],
) -> None:
    path = Path(cache_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        date=np.array(raw.date),
        ticker=np.array(raw.ticker),
        timestamps=raw.timestamps,
        event_types=raw.event_types,
        order_ids=raw.order_ids,
        sizes=raw.sizes,
        prices=raw.prices,
        directions=raw.directions,
        ask_prices=raw.ask_prices,
        ask_sizes=raw.ask_sizes,
        bid_prices=raw.bid_prices,
        bid_sizes=raw.bid_sizes,
        metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
    )


def reconstruct_raw_day_from_message(
    msg_path: str,
    ticker: str,
    date_str: str,
    n_levels: int = N_LEVELS,
    tick_size: float = 0.01,
    price_scaling: float = 0.0001,
    include_hidden_trade_ofi: bool = True,
) -> RawDay:
    """
    Replay a LOBSTER message_0.csv file and emit RawDay-compatible top-N L2 state.

    Hidden executions are preserved as event type 5 messages, but they do not
    change visible depth unless the package's orderbook state changes through a
    visible message.
    """
    del include_hidden_trade_ofi
    Order, Orderbook, package_version = _load_reconstructor_classes()
    msg = _read_message_array(msg_path)
    n_events = msg.shape[0]

    timestamps = msg[:, 0].astype(np.float64)
    event_types = msg[:, 1].astype(np.int32)
    order_ids = msg[:, 2].astype(np.int64)
    sizes = msg[:, 3].astype(np.int32)
    prices = msg[:, 4].astype(np.int64)
    directions = msg[:, 5].astype(np.int32)

    ask_prices = np.full((n_events, n_levels), ASK_MISSING_PRICE, dtype=np.int64)
    ask_sizes = np.zeros((n_events, n_levels), dtype=np.int32)
    bid_prices = np.full((n_events, n_levels), BID_MISSING_PRICE, dtype=np.int64)
    bid_sizes = np.zeros((n_events, n_levels), dtype=np.int32)

    orderbook = Orderbook(
        nlevels=n_levels,
        ticker=ticker,
        tick_size=tick_size,
        price_scaling=price_scaling,
        use_matching_engine=False,
    )

    skipped_rows = 0
    failed_rows = 0
    for idx in range(n_events):
        event_type = int(event_types[idx])
        event_name = _EVENT_MAP.get(event_type)
        direction_name = _DIRECTION_MAP.get(int(directions[idx]))
        if event_name is None or direction_name is None:
            skipped_rows += 1
        else:
            try:
                orderbook.process_order(
                    Order(
                        float(timestamps[idx]),
                        event_name,
                        int(order_ids[idx]),
                        int(sizes[idx]),
                        int(prices[idx]),
                        direction_name,
                    )
                )
            except Exception:
                failed_rows += 1

        ask_prices[idx], ask_sizes[idx] = _snapshot_side(
            orderbook.asks, n_levels, ASK_MISSING_PRICE
        )
        bid_prices[idx], bid_sizes[idx] = _snapshot_side(
            orderbook.bids, n_levels, BID_MISSING_PRICE
        )

    raw = RawDay(
        date=date_str,
        ticker=ticker,
        timestamps=timestamps,
        event_types=event_types,
        order_ids=order_ids,
        sizes=sizes,
        prices=prices,
        directions=directions,
        ask_prices=ask_prices,
        ask_sizes=ask_sizes,
        bid_prices=bid_prices,
        bid_sizes=bid_sizes,
    )
    raw.reconstruction_metadata = {
        "package_version": package_version,
        "n_levels": n_levels,
        "tick_size": tick_size,
        "price_scaling": price_scaling,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "skipped_reconstruction_rows": skipped_rows,
        "failed_reconstruction_rows": failed_rows,
        "package_warning_count": int(getattr(orderbook, "_warning_count", 0)),
        "missing_ask_price_sentinel": ASK_MISSING_PRICE,
        "missing_bid_price_sentinel": BID_MISSING_PRICE,
    }
    return raw


def reconstruct_raw_day_from_message_cached(
    msg_path: str,
    ticker: str,
    date_str: str,
    cache_dir: str | Path | None = None,
    rebuild_cache: bool = False,
    source_archive: str | None = None,
    source_message_name: str | None = None,
    n_levels: int = N_LEVELS,
    tick_size: float = 0.01,
    price_scaling: float = 0.0001,
) -> RawDay:
    cache_file = _cache_path(cache_dir, ticker, date_str) if cache_dir else None
    if cache_file and cache_file.exists() and not rebuild_cache:
        raw, _ = load_raw_day_cache(cache_file)
        return raw

    raw = reconstruct_raw_day_from_message(
        msg_path,
        ticker=ticker,
        date_str=date_str,
        n_levels=n_levels,
        tick_size=tick_size,
        price_scaling=price_scaling,
    )
    metadata = dict(getattr(raw, "reconstruction_metadata", {}))
    metadata.update({
        "source_archive": source_archive,
        "source_message_name": source_message_name or Path(msg_path).name,
    })
    raw.reconstruction_metadata = metadata
    if cache_file:
        save_raw_day_cache(raw, cache_file, metadata)
    return raw
