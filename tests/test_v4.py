from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.v4.core import (
    CANDIDATE_BUDGET,
    DAILY_TARGETS,
    SHORT_HORIZON_TARGETS,
    DailyPanel,
    SchemePair,
    TestVault,
    level1_trade_weight,
    validate_scheme_pair,
)
from src.v4.data import (
    INTRADAY_TARGET_SPECS,
    _calendar_split_cutoffs,
    _concat_panels,
    _standardize_and_align,
    raw_trade_depth_audit,
)
from src.v4.inference import (
    block_bootstrap_metric_difference,
    block_bootstrap_oos_r2,
    block_bootstrap_pnl,
    build_prediction_table,
    diebold_mariano_pairwise,
    multiple_testing_fdr,
    one_se_loss_band,
)
from src.v4.agent_search import agent_candidates_llm
from src.v4.experiment import _grid_candidates, _load_data_dirs_from_universe, _random_candidates
from src.v4.pnl import evaluate_pnl, pnl_contributions


def _raw_days(n=20):
    days = []
    for index in range(n):
        base = float(index + 1)
        values = np.full((2, 10), base)
        days.append({
            "date": f"2016-01-{index + 1:02d}",
            "bucket_start_sec": np.array([34200, 34500]),
            "open_price": np.array([100.0 + index, 100.25 + index]),
            "close_price": np.array([100.25 + index, 100.5 + index]),
            "spread_avg": np.array([0.02, 0.02]),
            "trade": values.copy(),
            "cancel": values.copy() * 2,
            "submit": values.copy() * 3,
            "open": 100.0 + index,
            "close": 100.5 + index,
            "spread": 0.02,
        })
    return days


def _raw_days_from(start: str, n: int):
    days = []
    for index, date in enumerate(pd.date_range(start, periods=n, freq="D")):
        base = float(index + 1)
        values = np.full((2, 10), base)
        days.append({
            "date": date.strftime("%Y-%m-%d"),
            "bucket_start_sec": np.array([34200, 34500]),
            "open_price": np.array([100.0 + index, 100.25 + index]),
            "close_price": np.array([100.25 + index, 100.5 + index]),
            "spread_avg": np.array([0.02, 0.02]),
            "trade": values.copy(),
            "cancel": values.copy() * 2,
            "submit": values.copy() * 3,
            "open": 100.0 + index,
            "close": 100.5 + index,
            "spread": 0.02,
        })
    return days


def _intraday_raw_days_from(start: str, n: int, buckets: int = 12):
    days = []
    for index, date in enumerate(pd.date_range(start, periods=n, freq="D")):
        base = float(index + 1)
        level_values = np.full((buckets, 10), base)
        open_price = 100.0 + index + np.arange(buckets) * 0.10
        close_price = open_price + 0.05
        days.append({
            "date": date.strftime("%Y-%m-%d"),
            "bucket_start_sec": 34200 + np.arange(buckets) * 60,
            "open_price": open_price,
            "close_price": close_price,
            "spread_avg": np.full(buckets, 0.02),
            "trade": level_values.copy(),
            "cancel": level_values.copy() * 2,
            "submit": level_values.copy() * 3,
            "open": float(open_price[0]),
            "close": float(close_price[-1]),
            "spread": 0.02,
        })
    return days


def test_daily_alignment_and_compounded_targets():
    panel = _standardize_and_align("PSA", _raw_days(), "5min")
    assert len(panel.frame) == 19
    assert panel.frame.loc[0, "date"] == "2016-01-01"
    assert panel.frame.loc[0, "target_date"] == "2016-01-02"
    compounded = (
        (1.0 + panel.frame["clop"].to_numpy())
        * (1.0 + panel.frame["tm_opcl"].to_numpy())
        - 1.0
    )
    np.testing.assert_allclose(compounded, panel.frame["clcl"], atol=1e-14)


def test_standardization_is_frozen_after_training():
    days = _raw_days()
    baseline = _standardize_and_align("PSA", days, "30min")
    changed = _raw_days()
    changed[-1]["trade"][:] = 1e12
    revised = _standardize_and_align("PSA", changed, "30min")
    train_mask = baseline.frame["split"].to_numpy() == "train"
    np.testing.assert_allclose(
        baseline.levels["trade"][train_mask],
        revised.levels["trade"][train_mask],
    )


def test_v4_uses_strict_shared_calendar_target_date_split():
    raw_by_ticker = {
        "AAA": {"5min": _raw_days_from("2022-01-03", 10)},
        "BBB": {"5min": _raw_days_from("2022-01-05", 8)},
    }
    split_cutoffs = _calendar_split_cutoffs(raw_by_ticker)
    panels = [
        _standardize_and_align(ticker, days["5min"], "5min", split_cutoffs)
        for ticker, days in raw_by_ticker.items()
    ]
    panel = _concat_panels(panels, "5min")
    train_end, val_end = split_cutoffs

    train = panel.frame[panel.frame["split"] == "train"]
    validation = panel.frame[panel.frame["split"] == "val"]
    test = panel.frame[panel.frame["split"] == "test"]

    assert train["target_date"].max() <= train_end
    assert validation["target_date"].min() > train_end
    assert validation["target_date"].max() <= val_end
    assert test["target_date"].min() > val_end
    assert set(panel.frame["ticker"]) == {"AAA", "BBB"}
    for _, ticker_frame in panel.frame.groupby("ticker"):
        assert set(ticker_frame["split"]) == {"train", "val", "test"}


def test_calendar_split_standardization_uses_training_rows_only():
    days = _raw_days_from("2022-01-03", 12)
    split_cutoffs = ("2022-01-08", "2022-01-10")
    baseline = _standardize_and_align("AAA", days, "30min", split_cutoffs)
    changed = _raw_days_from("2022-01-03", 12)
    for index in range(6, len(changed)):
        changed[index]["trade"][:] = 1e12
        changed[index]["cancel"][:] = 1e12
        changed[index]["submit"][:] = 1e12
    revised = _standardize_and_align("AAA", changed, "30min", split_cutoffs)
    train_mask = baseline.frame["split"].to_numpy() == "train"

    np.testing.assert_allclose(
        baseline.levels["trade"][train_mask],
        revised.levels["trade"][train_mask],
    )


def test_test_vault_requires_freeze():
    panel = _standardize_and_align("PSA", _raw_days(), "1d")
    vault = TestVault(panel)
    with pytest.raises(RuntimeError):
        vault.open_test("forbidden")
    vault.freeze(["model-a"])
    assert len(vault.open_test("final").frame) > 0
    assert [entry["event"] for entry in vault.access_log] == [
        "freeze", "test_access"
    ]


def test_triplet_budgets_are_complete_and_unique():
    grid = _grid_candidates()
    random = _random_candidates(7)
    assert len(grid) == len({candidate.key for candidate in grid}) == CANDIDATE_BUDGET
    assert len(random) == len({candidate.key for candidate in random}) == CANDIDATE_BUDGET
    assert all(set(candidate.as_dict()) == {"trade", "cancel", "submit"}
               for candidate in grid + random)
    assert all(candidate.as_dict()["trade"] == "level1" for candidate in grid + random)


def test_v4_default_universe_loader_uses_csv_tickers(tmp_path):
    universe = tmp_path / "universe.csv"
    universe.write_text(
        "ticker,gics_sector,data_dir\nBBB,Unknown,data_b\nAAA,Unknown,data_a\n",
        encoding="ascii",
    )
    assert _load_data_dirs_from_universe(str(universe)) == {
        "AAA": "data_a",
        "BBB": "data_b",
    }


def test_validator_enforces_signed_and_interpretable_classes():
    pair = SchemePair("pca", "ridge")
    weights = {
        "trade": level1_trade_weight(),
        "cancel": np.r_[0.5, -0.5, np.zeros(8)],
        "submit": np.r_[0.5, -0.5, np.zeros(8)],
    }
    assert validate_scheme_pair(pair, set(), weights) == (True, "OK")
    weights["trade"] = np.full(10, 0.1)
    assert not validate_scheme_pair(pair, set(), weights)[0]


def test_daily_panel_accepts_target_specific_panels():
    short_frame = pd.DataFrame({
        "ticker": ["AAA"],
        "date": ["2022-01-03"],
        "target_date": ["2022-01-03"],
        "split": ["train"],
        "bucket_start_sec": [34200],
        "ret_fwd_60s": [0.001],
        "entry_ret_fwd_60s": [100.0],
        "exit_ret_fwd_60s": [100.1],
        "entry_spread": [0.01],
        "exit_spread": [0.01],
    })
    panel = DailyPanel(short_frame, {signal: np.zeros((1, 10)) for signal in ("trade", "cancel", "submit")}, "1min")
    assert panel.bucket_size == "1min"
    daily_frame = pd.DataFrame({
        "ticker": ["AAA"],
        "date": ["2022-01-03"],
        "target_date": ["2022-01-04"],
        "split": ["train"],
        "clcl": [0.001],
        "entry_clcl": [100.0],
        "exit_clcl": [100.1],
        "entry_spread": [0.01],
        "exit_spread": [0.01],
    })
    DailyPanel(daily_frame, {signal: np.zeros((1, 10)) for signal in ("trade", "cancel", "submit")}, "1d")


def test_intraday_alignment_no_overnight_and_filters_invalid_rows():
    days = _intraday_raw_days_from("2022-01-03", 12, buckets=12)
    days[1]["close_price"][0] = np.nan
    panel = _standardize_and_align("AAA", days, "1min", ("2022-01-08", "2022-01-10"))
    # The additive design makes SHORT_HORIZON_TARGETS a union across intraday
    # panels; the 1min panel carries exactly its own spec's targets.
    one_min_targets = {
        INTRADAY_TARGET_SPECS["1min"]["contemp"],
        *INTRADAY_TARGET_SPECS["1min"]["forward"].keys(),
    }
    assert one_min_targets.issubset(panel.frame.columns)
    assert not set(DAILY_TARGETS).intersection(panel.frame.columns)
    assert np.all(panel.frame["date"] == panel.frame["target_date"])
    assert np.all(np.isfinite(panel.frame["ret_fwd_60s"]))
    assert np.all(np.isfinite(panel.frame["ret_fwd_5m"]))
    assert np.all(np.isfinite(panel.frame["ret_fwd_10m"]))
    assert np.all(panel.frame["bucket_start_sec"] <= 34260)
    assert set(panel.frame["split"]) == {"train", "val", "test"}


def test_one_share_pnl_matches_explicit_arithmetic():
    frame = pd.DataFrame({
        "ticker": ["PSA", "TFX"],
        "date": ["2016-01-01", "2016-01-01"],
        "target_date": ["2016-01-02", "2016-01-02"],
        "split": ["test", "test"],
        "clop": [0.01, -0.01],
        "tm_opcl": [0.01, -0.01],
        "clcl": [0.01, -0.01],
        "entry_clop": [100.0, 200.0],
        "exit_clop": [101.0, 198.0],
        "entry_tm_opcl": [100.0, 200.0],
        "exit_tm_opcl": [101.0, 198.0],
        "entry_clcl": [100.0, 200.0],
        "exit_clcl": [101.0, 198.0],
        "entry_spread": [0.02, 0.04],
        "exit_spread": [0.02, 0.04],
    })
    panel = DailyPanel(
        frame, {signal: np.zeros((2, 10)) for signal in ("trade", "cancel", "submit")},
        "1d",
    )
    result = evaluate_pnl(
        panel, "clcl", np.array([1.0, -1.0]), 0.5, -0.5,
        spread_multiplier=1.0, fee=0.003, slippage=0.0,
    )
    expected_gross = 1.0 + 2.0
    expected_cost = (0.02 + 0.006) + (0.04 + 0.006)
    assert result["gross_pnl"] == pytest.approx(expected_gross)
    assert result["net_pnl"] == pytest.approx(expected_gross - expected_cost)
    assert result["trade_count"] == 2
    assert "spread_cost" in result
    assert result["holding_period_label"] == "close to next close"


def test_pnl_contributions_sum_to_aggregate():
    panel = _standardize_and_align("PSA", _raw_days(), "1d")
    predictions = np.ones(len(panel.frame))
    result = evaluate_pnl(panel, "clcl", predictions, 0.5, -0.5, 1.0, 0.003, 0.0)
    contrib = pnl_contributions(panel, "clcl", predictions, 0.5, -0.5, 1.0, 0.003, 0.0)
    assert contrib["gross_pnl"].sum() == pytest.approx(result["gross_pnl"])
    assert contrib["net_pnl"].sum() == pytest.approx(result["net_pnl"])
    assert "position_change" in contrib.columns


def test_position_change_resets_at_target_date_boundary():
    frame = pd.DataFrame({
        "ticker": ["AAA", "AAA"],
        "date": ["2022-01-03", "2022-01-04"],
        "target_date": ["2022-01-03", "2022-01-04"],
        "split": ["test", "test"],
        "bucket_start_sec": [34200, 34200],
        "ret_fwd_60s": [0.001, 0.001],
        "entry_ret_fwd_60s": [100.0, 101.0],
        "exit_ret_fwd_60s": [100.1, 101.1],
        "entry_spread": [0.01, 0.01],
        "exit_spread": [0.01, 0.01],
    })
    panel = DailyPanel(
        frame,
        {signal: np.zeros((2, 10)) for signal in ("trade", "cancel", "submit")},
        "1min",
    )
    contrib = pnl_contributions(
        panel, "ret_fwd_60s", np.array([1.0, 1.0]), 0.5, -0.5, 1.0, 0.003, 0.0
    )
    np.testing.assert_allclose(contrib["position_change"], [1.0, 1.0])


def test_raw_trade_depth_audit_uses_unstandardized_bucket_arrays():
    days = _intraday_raw_days_from("2022-01-03", 2, buckets=12)
    clean = {"AAA": {"1min": days}}
    clean_audit = raw_trade_depth_audit(clean)
    assert clean_audit["warning"].any()

    days[0]["trade"][:, 1:] = 0.0
    days[1]["trade"][:, 1:] = 0.0
    clean_audit = raw_trade_depth_audit({"AAA": {"1min": days}})
    assert not clean_audit["warning"].any()
    assert clean_audit["sum_abs_deeper_level_trade_ofi"].sum() == 0.0

    days[0]["trade"][3, 4] = 7.0
    dirty_audit = raw_trade_depth_audit({"AAA": {"1min": days}})
    assert dirty_audit["warning"].any()
    assert dirty_audit["max_abs_deeper_level_trade_ofi"].max() == pytest.approx(7.0)


def test_inference_tables_are_finite_on_synthetic_data():
    panel = _standardize_and_align("PSA", _raw_days(), "1d")
    predictions_a = panel.frame["clcl"].to_numpy(dtype=float) * 0.5
    predictions_b = np.zeros(len(panel.frame))
    benchmark = np.full(len(panel.frame), panel.frame["clcl"].mean())
    table_a = build_prediction_table(
        panel, "clcl", "1d", "standard", "trade_l1|equal|equal",
        predictions_a, benchmark,
    )
    table_b = build_prediction_table(
        panel, "clcl", "1d", "grid", "trade_l1|ridge|ridge",
        predictions_b, benchmark,
    )
    predictions = pd.concat([table_a, table_b], ignore_index=True)
    assert np.isfinite(predictions[["actual", "prediction", "benchmark", "model_loss"]]).all().all()
    assert len(build_prediction_table(panel, "clcl", "1d", "bad", "x", np.full(len(panel.frame), np.nan), benchmark)) == 0

    r2 = block_bootstrap_oos_r2(predictions, n_boot=10, seed=1)
    diff = block_bootstrap_metric_difference(predictions, n_boot=10, seed=2)
    dm = diebold_mariano_pairwise(predictions)
    loss_band = one_se_loss_band(predictions)
    fdr = multiple_testing_fdr(dm)
    contrib = pnl_contributions(panel, "clcl", predictions_a, 0.0, -1.0, 1.0, 0.003, 0.0)
    contrib.insert(0, "triplet", "trade_l1|equal|equal")
    contrib.insert(0, "method", "standard")
    contrib.insert(0, "target", "clcl")
    contrib.insert(0, "bucket_size", "1d")
    boot_pnl = block_bootstrap_pnl(contrib, n_boot=10, seed=3)
    for table in (r2, diff, dm, loss_band, fdr, boot_pnl):
        assert not table.empty
    assert "method_note" in loss_band.columns
    assert "within_one_se_band" in loss_band.columns
    assert np.isfinite(r2["oos_r2"]).all()
    assert np.isfinite(diff["mse_diff"]).all()
    assert np.isfinite(dm["dm_stat"]).all()
    assert np.isfinite(boot_pnl["net_pnl"]).all()


class _StubFit:
    """Minimal stand-in for FittedCandidate (only the fields agent_search reads)."""

    def __init__(self, pair: SchemePair, validation_r2: float):
        self.triplet = pair
        self.validation_r2 = validation_r2


def test_agent_candidates_llm_dry_run_fills_budget_offline():
    # Dry-run uses fixed offline proposals: no Anthropic call, no API key, so this
    # also proves the genuine agent code path runs without network access.
    standard = [
        _StubFit(SchemePair("ridge", "pls"), 0.012),
        _StubFit(SchemePair("equal", "equal"), 0.000),
        _StubFit(SchemePair("pls", "ridge"), 0.004),
    ]

    def evaluator(candidate: SchemePair) -> _StubFit:
        # Deterministic, candidate-dependent score; never raises.
        score = (hash(candidate.key) % 1000) / 1e6
        return _StubFit(candidate, score)

    results, ledger = agent_candidates_llm(
        standard, evaluator, seed=0, model="offline", dry_run=True
    )

    # Contract parity with _agent_candidates: budget filled, unique candidates.
    assert len(results) == CANDIDATE_BUDGET
    keys = [r.triplet.key for r in results]
    assert len(set(keys)) == CANDIDATE_BUDGET
    assert all(r.triplet.as_dict()["trade"] == "level1" for r in results)

    # Ledger is well-formed and attributes proposals to the agent with a rationale.
    assert ledger and all(row["method"] == "agent" for row in ledger)
    evaluated = [row for row in ledger if row["validation_status"] == "evaluated"]
    assert len(evaluated) == CANDIDATE_BUDGET
    assert all(row["reason_proposed"] for row in evaluated)


def test_agent_candidates_llm_requires_standard_results():
    with pytest.raises(RuntimeError):
        agent_candidates_llm([], lambda c: None, dry_run=True)


def test_agent_candidates_llm_fails_loudly_when_api_yields_no_proposals(monkeypatch):
    # A real (non-dry-run) LLM run whose responses are empty/unparseable must NOT
    # silently fall back to a deterministic family-product slate labelled "agent".
    # It must raise, so a rerun cannot misreport heuristic results as agentic.
    import src.agents.hypothesis_agent as hypothesis_agent

    monkeypatch.setattr(
        hypothesis_agent, "call_hypothesis_agent", lambda *args, **kwargs: "sorry, no JSON here"
    )
    standard = [_StubFit(SchemePair("ridge", "pls"), 0.01)]
    with pytest.raises(RuntimeError, match="zero usable LLM proposals"):
        agent_candidates_llm(
            standard, lambda c: _StubFit(c, 0.0), seed=0, model="x", dry_run=False
        )
