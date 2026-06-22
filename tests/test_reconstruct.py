from __future__ import annotations

import numpy as np
import py7zr
import pytest

from src.data.decompose import decompose_day
from src.data.loader import (
    load_lobster_or_reconstructed_day_7z,
    load_reconstructed_lobster_day_7z,
)
from src.data.reconstruct import (
    ASK_MISSING_PRICE,
    BID_MISSING_PRICE,
    reconstruct_raw_day_from_message,
)
from src.data.sanity import combined_sanity_row

pytest.importorskip("lobster_reconstructor")


def _write_message(path, rows):
    np.savetxt(path, np.array(rows, dtype=float), delimiter=",", fmt="%.8f")


def test_reconstructed_raw_day_shapes_and_sorting(tmp_path):
    msg = tmp_path / "TEST_2022-01-03_24900000_57900000_message_0.csv"
    _write_message(msg, [
        [34200.0, 1, 1, 100, 1_000_000, 1],
        [34200.1, 1, 2, 200, 1_000_200, -1],
        [34200.2, 1, 3, 150, 999_900, 1],
        [34200.3, 1, 4, 175, 1_000_300, -1],
    ])

    raw = reconstruct_raw_day_from_message(str(msg), "TEST", "2022-01-03")

    assert raw.ask_prices.shape == (4, 10)
    assert raw.bid_prices.shape == (4, 10)
    np.testing.assert_array_equal(raw.ask_prices[-1, :2], [1_000_200, 1_000_300])
    np.testing.assert_array_equal(raw.bid_prices[-1, :2], [1_000_000, 999_900])
    assert raw.ask_prices[-1, 2] == ASK_MISSING_PRICE
    assert raw.bid_prices[-1, 2] == BID_MISSING_PRICE
    assert raw.ask_sizes[-1, 0] == 200
    assert raw.bid_sizes[-1, 0] == 100


def test_reconstructed_raw_day_flows_through_decompose(tmp_path):
    msg = tmp_path / "TEST_2022-01-03_24900000_57900000_message_0.csv"
    _write_message(msg, [
        [34200.0, 1, 1, 100, 1_000_000, 1],
        [34200.1, 1, 2, 200, 1_000_200, -1],
        [34200.2, 4, 2, 50, 1_000_200, -1],
        [34200.3, 2, 1, 20, 1_000_000, 1],
    ])

    raw = reconstruct_raw_day_from_message(str(msg), "TEST", "2022-01-03")
    decomposed = decompose_day(raw)

    assert decomposed.trade_ofi.shape == (4, 10)
    assert decomposed.cancel_ofi.shape == (4, 10)
    assert decomposed.submit_ofi.shape == (4, 10)
    assert decomposed.trade_ofi[2, 0] == 50
    assert decomposed.cancel_ofi[3, 0] == -20


def test_hidden_execution_policy_is_visible_mapping_only(tmp_path):
    msg = tmp_path / "TEST_2022-01-03_24900000_57900000_message_0.csv"
    _write_message(msg, [
        [34200.0, 1, 1, 100, 1_000_000, 1],
        [34200.1, 1, 2, 100, 1_000_200, -1],
        [34200.2, 5, 90, 10, 1_000_000, 1],
        [34200.3, 5, 91, 10, 999_800, 1],
    ])

    raw = reconstruct_raw_day_from_message(str(msg), "TEST", "2022-01-03")
    row = combined_sanity_row(raw, decompose_day(raw))

    assert row["hidden_exec_count"] == 2
    assert row["hidden_exec_mapped_to_visible_level_count"] == 1
    assert row["hidden_exec_unmapped_count"] == 1


def test_message_only_7z_loader_uses_reconstruction_cache(tmp_path):
    msg_name = "TEST_2022-01-03_24900000_57900000_message_0.csv"
    msg = tmp_path / msg_name
    _write_message(msg, [
        [34200.0, 1, 1, 100, 1_000_000, 1],
        [34200.1, 1, 2, 200, 1_000_200, -1],
    ])
    archive = tmp_path / "TEST.7z"
    with py7zr.SevenZipFile(archive, "w") as z:
        z.write(msg, arcname=msg_name)

    cache_dir = tmp_path / "cache"
    raw = load_lobster_or_reconstructed_day_7z(
        str(archive), "TEST", "2022-01-03", cache_dir=cache_dir
    )
    cached = load_lobster_or_reconstructed_day_7z(
        str(archive), "TEST", "2022-01-03", cache_dir=cache_dir
    )

    assert raw.ask_prices.shape == (2, 10)
    assert cached.bid_prices[1, 0] == 1_000_000
    assert (cache_dir / "TEST" / "2022-01-03_rawday.npz").exists()


def test_reconstructed_7z_loader_does_not_extract_on_cache_hit(tmp_path, monkeypatch):
    msg_name = "TEST_2022-01-03_24900000_57900000_message_0.csv"
    msg = tmp_path / msg_name
    _write_message(msg, [
        [34200.0, 1, 1, 100, 1_000_000, 1],
        [34200.1, 1, 2, 200, 1_000_200, -1],
    ])
    archive = tmp_path / "TEST.7z"
    with py7zr.SevenZipFile(archive, "w") as z:
        z.write(msg, arcname=msg_name)

    cache_dir = tmp_path / "cache"
    load_reconstructed_lobster_day_7z(
        str(archive),
        "TEST",
        "2022-01-03",
        cache_dir=cache_dir,
        archive_names=[msg_name],
    )

    class FailingSevenZipFile:
        def __init__(self, *args, **kwargs):
            raise AssertionError("cache hit should not open or extract archive")

    monkeypatch.setattr(py7zr, "SevenZipFile", FailingSevenZipFile)
    cached = load_reconstructed_lobster_day_7z(
        str(archive),
        "TEST",
        "2022-01-03",
        cache_dir=cache_dir,
        archive_names=[msg_name],
    )

    assert cached.ask_prices.shape == (2, 10)

    cached_from_wrapper = load_lobster_or_reconstructed_day_7z(
        str(archive),
        "TEST",
        "2022-01-03",
        cache_dir=cache_dir,
    )

    assert cached_from_wrapper.bid_prices[1, 0] == 1_000_000
