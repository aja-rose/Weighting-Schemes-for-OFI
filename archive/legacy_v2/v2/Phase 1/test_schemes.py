"""
Unit tests for Phase 1 weighting schemes.

Tests verify the contract every scheme must satisfy:
  1. Shape: w.shape == (n_levels,)
  2. Non-negative: all w[k] >= 0
  3. Sum to one: sum(w) == 1.0 (within floating-point tolerance)
  4. No NaN or Inf

Also tests scheme-specific properties (monotonicity, expected ordering,
integration with real LOBSTER data).

Run with:
    cd "Phase 1"
    python3 -m pytest test_schemes.py -v
"""

import sys
import os
import numpy as np
import pytest

# Allow import from Phase 1 directory
sys.path.insert(0, os.path.dirname(__file__))
from schemes import (
    equal_weight,
    inverse_level,
    exponential_decay,
    volume_proportional,
    queue_proportional,
    elastic_net_learned,
    pca_integrated,
    compute_avg_queue,
)

N_LEVELS = 10
N_TRAIN = 500
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_synthetic_data(n_train=N_TRAIN, n_levels=N_LEVELS, seed=42):
    """
    Synthetic LOB training data that mimics real LOBSTER statistics:
    - OFI: decreasing variance with depth (level 1 most volatile)
    - bid/ask sizes: increasing with depth (deeper levels have larger queues)
    - Returns: weak positive correlation with level-1 OFI
    """
    rng = np.random.default_rng(seed)
    # OFI: std decreases from ~200 at level 1 to ~100 at level 10
    stds = np.linspace(200, 100, n_levels)
    ofi = rng.normal(0, stds, size=(n_train, n_levels))

    # bid/ask sizes: larger queues at deeper levels
    queue_base = np.linspace(200, 800, n_levels)
    bid_sizes = rng.exponential(queue_base, size=(n_train, n_levels))
    ask_sizes = rng.exponential(queue_base, size=(n_train, n_levels))

    # Returns: signal from level 1 OFI + noise
    returns = 0.0001 * ofi[:, 0] + rng.normal(0, 0.03, size=n_train)

    return ofi, bid_sizes, ask_sizes, returns


OFI_TRAIN, BID_SIZES, ASK_SIZES, RETURNS = make_synthetic_data()


# ---------------------------------------------------------------------------
# Generic contract tests (parametrized over all schemes)
# ---------------------------------------------------------------------------

def assert_valid_weight_vector(w, n_levels=N_LEVELS, name=""):
    assert isinstance(w, np.ndarray), f"{name}: expected ndarray"
    assert w.shape == (n_levels,), f"{name}: shape {w.shape} != ({n_levels},)"
    assert np.all(np.isfinite(w)), f"{name}: contains NaN or Inf"
    assert np.all(w >= 0), f"{name}: contains negative weights"
    assert np.isclose(w.sum(), 1.0, atol=1e-8), f"{name}: sum={w.sum():.10f} != 1.0"


class TestEqualWeight:
    def test_contract(self):
        assert_valid_weight_vector(equal_weight(N_LEVELS), name="equal_weight")

    def test_uniform(self):
        w = equal_weight(10)
        assert np.allclose(w, 1.0 / 10), "all weights should be 1/K"

    def test_different_n_levels(self):
        for k in [1, 3, 5, 10]:
            w = equal_weight(k)
            assert_valid_weight_vector(w, n_levels=k, name=f"equal_weight(k={k})")


class TestInverseLevel:
    def test_contract(self):
        assert_valid_weight_vector(inverse_level(N_LEVELS), name="inverse_level")

    def test_monotone_decreasing(self):
        w = inverse_level(10)
        assert np.all(np.diff(w) < 0), "weights must decrease with level"

    def test_level1_dominates(self):
        w = inverse_level(10)
        assert w[0] > w[1] > w[9], "level 1 must be highest, level 10 lowest"

    def test_ratio(self):
        w = inverse_level(10)
        # w_1/w_2 should be 2 (since 1/1 / 1/2 = 2) before normalization
        raw = 1.0 / np.arange(1, 11)
        assert np.isclose(w[0] / w[1], raw[0] / raw[1], rtol=1e-6)


class TestExponentialDecay:
    def test_contract(self):
        assert_valid_weight_vector(exponential_decay(N_LEVELS, lam=0.3), name="exp_decay")

    def test_monotone_decreasing(self):
        for lam in [0.1, 0.3, 0.5, 1.0]:
            w = exponential_decay(10, lam)
            assert np.all(np.diff(w) < 0), f"lam={lam}: weights must decrease"

    def test_larger_lambda_more_concentrated(self):
        w_slow = exponential_decay(10, lam=0.1)
        w_fast = exponential_decay(10, lam=1.0)
        assert w_fast[0] > w_slow[0], "larger λ → more weight on level 1"
        assert w_fast[9] < w_slow[9], "larger λ → less weight on level 10"

    def test_invalid_lambda(self):
        with pytest.raises(ValueError):
            exponential_decay(10, lam=0.0)
        with pytest.raises(ValueError):
            exponential_decay(10, lam=-0.5)

    def test_limit_small_lambda_approaches_equal(self):
        w = exponential_decay(10, lam=1e-6)
        assert np.allclose(w, 1.0 / 10, atol=1e-4), "λ→0 should approach equal weight"

    def test_different_n_levels(self):
        for k in [1, 3, 5, 10]:
            assert_valid_weight_vector(exponential_decay(k, lam=0.3), n_levels=k)


class TestVolumeProportional:
    def test_contract(self):
        w = volume_proportional(OFI_TRAIN)
        assert_valid_weight_vector(w, name="volume_proportional")

    def test_top_heavy(self):
        w = volume_proportional(OFI_TRAIN)
        # With decreasing OFI std, level 1 should get highest weight
        assert w[0] == w.max(), "level 1 (highest activity) should have highest weight"

    def test_decreasing_pattern(self):
        w = volume_proportional(OFI_TRAIN)
        # Should be roughly monotone decreasing given our synthetic data
        assert w[0] > w[9], "level 1 weight should exceed level 10 weight"

    def test_all_nan_fallback(self):
        ofi_nan = np.full((100, 10), np.nan)
        w = volume_proportional(ofi_nan)
        assert_valid_weight_vector(w, name="volume_proportional_nan_fallback")
        assert np.allclose(w, 1.0 / 10), "all-NaN input should fall back to equal weight"

    def test_constant_ofi_fallback(self):
        ofi_const = np.zeros((100, 10))
        w = volume_proportional(ofi_const)
        assert_valid_weight_vector(w, name="volume_proportional_zero")
        assert np.allclose(w, 1.0 / 10), "zero OFI should fall back to equal weight"


class TestQueueProportional:
    def test_contract(self):
        w = queue_proportional(BID_SIZES, ASK_SIZES)
        assert_valid_weight_vector(w, name="queue_proportional")

    def test_bottom_heavy(self):
        # Our synthetic bid/ask sizes increase with depth
        w = queue_proportional(BID_SIZES, ASK_SIZES)
        assert w[9] > w[0], "deeper levels (larger queues) should get more weight"

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            queue_proportional(BID_SIZES, ASK_SIZES[:, :5])

    def test_symmetric_bid_ask(self):
        # Equal bid and ask sizes at each level: weights proportional to 2 * mean(size)
        bid = np.ones((100, 10)) * np.arange(1, 11)  # level k has size k
        ask = bid.copy()
        w = queue_proportional(bid, ask)
        assert_valid_weight_vector(w, name="queue_proportional_symmetric")
        # deeper levels should get more weight
        assert w[9] > w[0]


class TestElasticNetLearned:
    def test_contract(self):
        w, best_alpha, l1_ratio = elastic_net_learned(OFI_TRAIN, RETURNS)
        assert_valid_weight_vector(w, name="elastic_net_learned")
        assert isinstance(best_alpha, float)
        assert isinstance(l1_ratio, float)

    def test_fallback_on_tiny_data(self):
        small_ofi = OFI_TRAIN[:5]
        small_ret = RETURNS[:5]
        w, alpha, _ = elastic_net_learned(small_ofi, small_ret)
        assert_valid_weight_vector(w, name="elastic_net_tiny_data")
        assert np.allclose(w, 1.0 / 10), "should fall back to equal weight"

    def test_fallback_on_nan_data(self):
        ofi_nan = np.full_like(OFI_TRAIN, np.nan)
        w, alpha, _ = elastic_net_learned(ofi_nan, RETURNS)
        assert_valid_weight_vector(w, name="elastic_net_nan_fallback")

    def test_l1_ratio_passthrough(self):
        _, _, l1_out = elastic_net_learned(OFI_TRAIN, RETURNS, l1_ratio=0.8)
        assert l1_out == 0.8

    def test_level1_gets_nonzero_weight(self):
        w, _, _ = elastic_net_learned(OFI_TRAIN, RETURNS)
        # Level 1 has the strongest signal; should not be zeroed out
        assert w[0] > 0, "level 1 should receive nonzero weight"


class TestPcaIntegrated:
    def test_contract_with_queue(self):
        avg_q = compute_avg_queue(BID_SIZES, ASK_SIZES)
        w, evr = pca_integrated(OFI_TRAIN, avg_queue_k=avg_q)
        assert_valid_weight_vector(w, name="pca_integrated_with_queue")
        assert 0.0 < evr <= 1.0, f"explained variance {evr} should be in (0, 1]"

    def test_contract_without_queue(self):
        w, evr = pca_integrated(OFI_TRAIN)
        assert_valid_weight_vector(w, name="pca_integrated_no_queue")

    def test_explained_variance_reasonable(self):
        avg_q = compute_avg_queue(BID_SIZES, ASK_SIZES)
        _, evr = pca_integrated(OFI_TRAIN, avg_queue_k=avg_q)
        assert evr > 0.3, f"PC1 should explain at least 30% of variance, got {evr:.3f}"

    def test_fallback_on_tiny_data(self):
        w, evr = pca_integrated(OFI_TRAIN[:5])
        assert_valid_weight_vector(w, name="pca_integrated_tiny_data")

    def test_queue_normalization_effect(self):
        avg_q = compute_avg_queue(BID_SIZES, ASK_SIZES)
        w_with_q, _ = pca_integrated(OFI_TRAIN, avg_queue_k=avg_q)
        w_no_q, _ = pca_integrated(OFI_TRAIN)
        # Both should be valid; they should differ since normalizations differ
        assert not np.allclose(w_with_q, w_no_q, atol=1e-4), \
            "queue normalization should affect PCA weights"


class TestComputeAvgQueue:
    def test_shape(self):
        q = compute_avg_queue(BID_SIZES, ASK_SIZES)
        assert q.shape == (N_LEVELS,)

    def test_positive(self):
        q = compute_avg_queue(BID_SIZES, ASK_SIZES)
        assert np.all(q > 0), "average queue depths should be positive"

    def test_increasing_with_depth(self):
        q = compute_avg_queue(BID_SIZES, ASK_SIZES)
        assert q[9] > q[0], "deeper levels should have larger average queues"


# ---------------------------------------------------------------------------
# Integration test with real LOBSTER data
# ---------------------------------------------------------------------------

class TestWithRealData:
    """Load a real LOBSTER day and verify all schemes produce valid weights."""

    @pytest.fixture(scope="class")
    def real_data(self):
        data_dir = os.path.join(
            os.path.dirname(__file__),
            "..", "LOBSTER_Sample",
            "_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10",
        )
        msg_file = os.path.join(data_dir, "PSA_2016-01-28_24900000_57900000_message_10.csv")
        book_file = os.path.join(data_dir, "PSA_2016-01-28_24900000_57900000_orderbook_10.csv")
        if not os.path.exists(msg_file):
            pytest.skip("LOBSTER sample data not found")
        import importlib.util
        loader_path = os.path.join(os.path.dirname(__file__), "..", "Phase 0", "data_loader.py")
        spec = importlib.util.spec_from_file_location("data_loader", loader_path)
        data_loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(data_loader)
        df = data_loader.load_lobster_day(msg_file, book_file)
        return df

    def test_all_schemes_on_real_data(self, real_data):
        df = real_data
        n_levels = 10
        ofi_cols = [f"OFI_{k}" for k in range(1, n_levels + 1)]
        bid_cols = [f"bid_size_{k}" for k in range(1, n_levels + 1)]
        ask_cols = [f"ask_size_{k}" for k in range(1, n_levels + 1)]
        ret_col = "return_1"

        valid_mask = df["mid_price"].notna()
        ofi = df.loc[valid_mask, ofi_cols].values
        bids = df.loc[valid_mask, bid_cols].values
        asks = df.loc[valid_mask, ask_cols].values
        rets = df.loc[valid_mask, ret_col].values

        avg_q = compute_avg_queue(bids, asks)

        # Static schemes
        for name, w in [
            ("equal_weight", equal_weight(n_levels)),
            ("inverse_level", inverse_level(n_levels)),
            ("exponential_decay", exponential_decay(n_levels, lam=0.3)),
        ]:
            assert_valid_weight_vector(w, n_levels=n_levels, name=name)

        # Data-dependent schemes
        w_vol = volume_proportional(ofi)
        assert_valid_weight_vector(w_vol, n_levels=n_levels, name="volume_proportional")

        w_q = queue_proportional(bids, asks)
        assert_valid_weight_vector(w_q, n_levels=n_levels, name="queue_proportional")

        # Use first 5000 events as training (faster test)
        w_en, alpha, _ = elastic_net_learned(ofi[:5000], rets[:5000])
        assert_valid_weight_vector(w_en, n_levels=n_levels, name="elastic_net_learned")

        w_pca, evr = pca_integrated(ofi[:5000], avg_queue_k=avg_q)
        assert_valid_weight_vector(w_pca, n_levels=n_levels, name="pca_integrated")

        print(f"\nReal data weight vectors:")
        print(f"  equal:    {equal_weight(n_levels).round(3)}")
        print(f"  inv_lvl:  {inverse_level(n_levels).round(3)}")
        print(f"  exp_0.3:  {exponential_decay(n_levels, 0.3).round(3)}")
        print(f"  vol_prop: {w_vol.round(3)}")
        print(f"  que_prop: {w_q.round(3)}")
        print(f"  elasnet:  {w_en.round(3)}  (alpha={alpha:.4f})")
        print(f"  pca:      {w_pca.round(3)}  (PC1 EVR={evr:.3f})")


if __name__ == "__main__":
    # Quick smoke test without pytest
    print("Running smoke tests for all schemes...")
    ofi, bids, asks, rets = make_synthetic_data()
    avg_q = compute_avg_queue(bids, asks)

    schemes = {
        "equal_weight":        equal_weight(N_LEVELS),
        "inverse_level":       inverse_level(N_LEVELS),
        "exp_decay_0.3":       exponential_decay(N_LEVELS, lam=0.3),
        "volume_proportional": volume_proportional(ofi),
        "queue_proportional":  queue_proportional(bids, asks),
    }
    w_en, alpha, _ = elastic_net_learned(ofi, rets)
    w_pca, evr = pca_integrated(ofi, avg_queue_k=avg_q)
    schemes["elastic_net"] = w_en
    schemes["pca_integrated"] = w_pca

    print(f"\n{'Scheme':<22} {'w[0]':>7} {'w[1]':>7} {'w[4]':>7} {'w[9]':>7} {'sum':>7}  status")
    print("-" * 70)
    all_ok = True
    for name, w in schemes.items():
        ok = (
            w.shape == (N_LEVELS,)
            and np.all(np.isfinite(w))
            and np.all(w >= 0)
            and np.isclose(w.sum(), 1.0, atol=1e-8)
        )
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"  {name:<20} {w[0]:>7.4f} {w[1]:>7.4f} {w[4]:>7.4f} {w[9]:>7.4f} {w.sum():>7.4f}  {status}")

    extra_info = {
        "elastic_net": f"best_alpha={alpha:.4e}",
        "pca_integrated": f"PC1_EVR={evr:.3f}",
    }
    for k, v in extra_info.items():
        print(f"  [{k}] {v}")

    print(f"\n{'All tests passed!' if all_ok else 'SOME TESTS FAILED'}")
