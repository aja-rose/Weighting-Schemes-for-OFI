"""Phase 4: Unit tests for stratified analysis, statistical testing, and PnL."""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stratified_evaluation import (
    classify_time_of_day, compute_day_stats,
    build_prediction_frame, add_day_strata, compute_stratified_r2,
    MARKET_OPEN_SEC, OPEN_END_SEC, CLOSE_START_SEC,
)
from statistical_tests import (
    newey_west_variance, diebold_mariano, pairwise_dm_tests,
    model_confidence_set, _block_bootstrap_indices, _vectorized_nw,
)
from pnl_analysis import simulate_pnl, pnl_by_stratum


# ---------------------------------------------------------------------------
# Synthetic data factories
# ---------------------------------------------------------------------------

def _make_synthetic_daily_data(n_days=30, n_bins=390, n_levels=10, seed=42):
    """Mimics the binned DataFrame produced by Phase 2 time_aggregation."""
    rng = np.random.default_rng(seed)
    daily_data = {}

    for d in range(n_days):
        date_str = f"2016-{(d // 28) + 1:02d}-{(d % 28) + 1:02d}"

        data = {
            'mid_price': 245.0 + rng.normal(0, 0.5, n_bins),
            'spread': 3000 + rng.exponential(500, n_bins),
            'timestamp': np.linspace(34200, 57540, n_bins),
            'bin_start_sec': (np.arange(n_bins) * 60 + 34200).astype(float),
        }

        for k in range(1, n_levels + 1):
            data[f'OFI_{k}'] = rng.normal(0, 10 / k, n_bins)
            data[f'bid_size_{k}'] = rng.exponential(100, n_bins)
            data[f'ask_size_{k}'] = rng.exponential(100, n_bins)

        for h in [1, 5, 10]:
            ret = rng.normal(0, 0.05, n_bins)
            ret[-h:] = np.nan
            data[f'return_{h}'] = ret

        daily_data[date_str] = pd.DataFrame(data)

    return daily_data


def _make_prediction_df(n=1000, n_schemes=3, seed=42):
    """Aligned prediction DataFrame for testing stats / PnL."""
    rng = np.random.default_rng(seed)

    schemes = [f'scheme_{i}' for i in range(n_schemes)]
    records = {
        'scheme': [], 'horizon': [], 'date': [], 'bin_idx': [],
        'actual': [], 'predicted': [], 'hist_mean': [],
        'weighted_ofi': [], 'half_spread_pct': [], 'bin_start_sec': [],
        'time_of_day': [], 'vol_quartile': [], 'spread_quartile': [],
    }

    actuals = rng.normal(0, 1, n)
    for s_idx, scheme in enumerate(schemes):
        noise = rng.normal(0, 0.5 + s_idx * 0.3, n)
        preds = actuals + noise

        for i in range(n):
            records['scheme'].append(scheme)
            records['horizon'].append(1)
            records['date'].append(f"2016-01-{(i // 50) + 1:02d}")
            records['bin_idx'].append(i % 50)
            records['actual'].append(actuals[i])
            records['predicted'].append(preds[i])
            records['hist_mean'].append(0.0)
            records['weighted_ofi'].append(rng.normal(0, 1))
            records['half_spread_pct'].append(0.05)
            records['bin_start_sec'].append(34200 + (i % 50) * 60)
            records['time_of_day'].append('midday')
            records['vol_quartile'].append(rng.integers(1, 5))
            records['spread_quartile'].append(rng.integers(1, 5))

    return pd.DataFrame(records)


# ===================================================================
# classify_time_of_day
# ===================================================================

class TestClassifyTimeOfDay:
    def test_open_start(self):
        assert classify_time_of_day(MARKET_OPEN_SEC) == 'open'

    def test_open_end(self):
        assert classify_time_of_day(OPEN_END_SEC - 1) == 'open'

    def test_midday_start(self):
        assert classify_time_of_day(OPEN_END_SEC) == 'midday'

    def test_midday_middle(self):
        assert classify_time_of_day(45000) == 'midday'

    def test_close_start(self):
        assert classify_time_of_day(CLOSE_START_SEC) == 'close'

    def test_close_end(self):
        assert classify_time_of_day(57540) == 'close'


# ===================================================================
# compute_day_stats
# ===================================================================

class TestComputeDayStats:
    def test_output_shape(self):
        dd = _make_synthetic_daily_data(n_days=30)
        stats = compute_day_stats(dd, min_train_days=20)
        assert len(stats) == 10
        assert 'vol_quartile' in stats.columns
        assert 'spread_quartile' in stats.columns

    def test_quartile_range(self):
        dd = _make_synthetic_daily_data(n_days=40)
        stats = compute_day_stats(dd, min_train_days=20)
        assert stats['vol_quartile'].min() >= 1
        assert stats['vol_quartile'].max() <= 4
        assert stats['spread_quartile'].min() >= 1
        assert stats['spread_quartile'].max() <= 4

    def test_few_days_no_crash(self):
        dd = _make_synthetic_daily_data(n_days=22)
        stats = compute_day_stats(dd, min_train_days=20)
        assert len(stats) == 2


# ===================================================================
# Newey-West HAC variance
# ===================================================================

class TestNeweyWest:
    def test_white_noise_zero_lag(self):
        rng = np.random.default_rng(42)
        d = rng.normal(0, 1, 10000)
        nw = newey_west_variance(d, max_lag=0)
        assert abs(nw - 1.0) < 0.1

    def test_positive_autocorrelation_increases_variance(self):
        rng = np.random.default_rng(42)
        eps = rng.normal(0, 1, 10000)
        d = eps[1:] + 0.5 * eps[:-1]
        nw_0 = newey_west_variance(d, max_lag=0)
        nw_5 = newey_west_variance(d, max_lag=5)
        assert nw_5 > nw_0

    def test_deterministic(self):
        d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        nw = newey_west_variance(d, max_lag=0)
        expected = np.var(d, ddof=0)
        assert abs(nw - expected) < 1e-10

    def test_vectorized_matches_scalar(self):
        rng = np.random.default_rng(99)
        D = rng.normal(0, 1, (500, 4))
        nw_vec = _vectorized_nw(D, max_lag=3)
        for col in range(4):
            nw_scalar = newey_west_variance(D[:, col], max_lag=3)
            assert abs(nw_vec[col] - nw_scalar) < 1e-10


# ===================================================================
# Diebold-Mariano
# ===================================================================

class TestDieboldMariano:
    def test_identical_forecasts(self):
        rng = np.random.default_rng(42)
        e = rng.normal(0, 1, 5000)
        dm, pv = diebold_mariano(e, e, horizon=1)
        assert abs(dm) < 0.01
        assert pv > 0.5

    def test_clearly_different(self):
        rng = np.random.default_rng(42)
        e_good = rng.normal(0, 0.1, 5000)
        e_bad = rng.normal(0, 2.0, 5000)
        dm, pv = diebold_mariano(e_good, e_bad, horizon=1)
        assert dm < 0
        assert pv < 0.01

    def test_horizon_finite(self):
        rng = np.random.default_rng(42)
        a = rng.normal(0, 1, 5000)
        b = rng.normal(0, 1.1, 5000)
        _, pv1 = diebold_mariano(a, b, horizon=1)
        _, pv10 = diebold_mariano(a, b, horizon=10)
        assert np.isfinite(pv1)
        assert np.isfinite(pv10)

    def test_symmetry(self):
        rng = np.random.default_rng(42)
        a = rng.normal(0, 1, 5000)
        b = rng.normal(0, 1.5, 5000)
        dm_ab, pv_ab = diebold_mariano(a, b, horizon=1)
        dm_ba, pv_ba = diebold_mariano(b, a, horizon=1)
        assert abs(dm_ab + dm_ba) < 1e-10
        assert abs(pv_ab - pv_ba) < 1e-10


# ===================================================================
# pairwise_dm_tests
# ===================================================================

class TestPairwiseDM:
    def test_output_shape(self):
        df = _make_prediction_df(n=500, n_schemes=3)
        dm = pairwise_dm_tests(df, horizon=1)
        assert len(dm) == 3  # C(3,2)

    def test_bonferroni_weakens(self):
        df = _make_prediction_df(n=500, n_schemes=3)
        dm = pairwise_dm_tests(df, horizon=1)
        for _, r in dm.iterrows():
            if np.isfinite(r['p_value']):
                assert r['bonferroni_p'] >= r['p_value']

    def test_correct_columns(self):
        df = _make_prediction_df(n=200, n_schemes=2)
        dm = pairwise_dm_tests(df, horizon=1)
        expected_cols = {'scheme_a', 'scheme_b', 'dm_stat', 'p_value',
                         'bonferroni_p', 'significant'}
        assert expected_cols.issubset(dm.columns)


# ===================================================================
# block bootstrap
# ===================================================================

class TestBlockBootstrap:
    def test_length(self):
        rng = np.random.default_rng(0)
        idx = _block_bootstrap_indices(100, 10, rng)
        assert len(idx) == 100

    def test_valid_range(self):
        rng = np.random.default_rng(0)
        idx = _block_bootstrap_indices(100, 10, rng)
        assert idx.min() >= 0
        assert idx.max() < 100

    def test_block_length_exceeds_T(self):
        rng = np.random.default_rng(0)
        idx = _block_bootstrap_indices(5, 20, rng)
        assert len(idx) == 5


# ===================================================================
# Model Confidence Set
# ===================================================================

class TestModelConfidenceSet:
    def test_clear_winner_included(self):
        rng = np.random.default_rng(42)
        n = 2000
        actuals = rng.normal(0, 1, n)
        records = []
        for scheme, sigma in [('best', 0.1), ('mid', 0.5), ('worst', 2.0)]:
            errs = rng.normal(0, sigma, n)
            for i in range(n):
                records.append({
                    'scheme': scheme, 'horizon': 1,
                    'date': f"d{i//50}", 'bin_idx': i % 50,
                    'actual': actuals[i],
                    'predicted': actuals[i] - errs[i],
                    'hist_mean': 0.0,
                })
        mcs = model_confidence_set(
            pd.DataFrame(records), horizon=1, n_bootstrap=200,
        )
        assert 'best' in mcs['mcs_members']
        assert len(mcs['mcs_members']) < 3

    def test_identical_models_all_in_mcs(self):
        rng = np.random.default_rng(42)
        n = 500
        actuals = rng.normal(0, 1, n)
        noise = rng.normal(0, 0.5, n)
        records = []
        for scheme in ['a', 'b', 'c']:
            for i in range(n):
                records.append({
                    'scheme': scheme, 'horizon': 1,
                    'date': f"d{i//50}", 'bin_idx': i % 50,
                    'actual': actuals[i],
                    'predicted': actuals[i] - noise[i],
                    'hist_mean': 0.0,
                })
        mcs = model_confidence_set(
            pd.DataFrame(records), horizon=1, n_bootstrap=200,
        )
        assert len(mcs['mcs_members']) == 3

    def test_monotone_p_values(self):
        rng = np.random.default_rng(42)
        n = 2000
        actuals = rng.normal(0, 1, n)
        records = []
        for scheme, sigma in [('a', 0.1), ('b', 0.3), ('c', 0.8), ('d', 2.0)]:
            errs = rng.normal(0, sigma, n)
            for i in range(n):
                records.append({
                    'scheme': scheme, 'horizon': 1,
                    'date': f"d{i//50}", 'bin_idx': i % 50,
                    'actual': actuals[i],
                    'predicted': actuals[i] - errs[i],
                    'hist_mean': 0.0,
                })
        mcs = model_confidence_set(
            pd.DataFrame(records), horizon=1, n_bootstrap=200,
        )
        elim_pvs = [p for _, p in mcs['elimination_order']]
        for i in range(1, len(elim_pvs)):
            assert mcs['p_values'][mcs['elimination_order'][i][0]] >= \
                   mcs['p_values'][mcs['elimination_order'][i-1][0]]


# ===================================================================
# PnL simulation
# ===================================================================

class TestSimulatePnl:
    def test_positive_signal_positive_return(self):
        df = pd.DataFrame({
            'scheme': ['s'] * 100,
            'horizon': [1] * 100,
            'actual': [0.1] * 100,
            'weighted_ofi': [1.0] * 100,
            'half_spread_pct': [0.0] * 100,
        })
        pnl = simulate_pnl(df, horizon=1)
        assert pnl['gross_pnl_pct'].values[0] > 0
        assert pnl['net_pnl_pct'].values[0] > 0

    def test_costs_reduce_pnl(self):
        df = pd.DataFrame({
            'scheme': ['s'] * 100,
            'horizon': [1] * 100,
            'actual': [0.1] * 100,
            'weighted_ofi': [1.0] * 100,
            'half_spread_pct': [0.01] * 100,
        })
        pnl = simulate_pnl(df, horizon=1)
        assert pnl['gross_pnl_pct'].values[0] > pnl['net_pnl_pct'].values[0]

    def test_no_trades_at_threshold(self):
        df = pd.DataFrame({
            'scheme': ['s'] * 100,
            'horizon': [1] * 100,
            'actual': [0.1] * 100,
            'weighted_ofi': [0.0] * 100,
            'half_spread_pct': [0.01] * 100,
        })
        pnl = simulate_pnl(df, horizon=1, threshold=0.0)
        assert pnl['n_trades'].values[0] == 0

    def test_short_position(self):
        df = pd.DataFrame({
            'scheme': ['s'] * 100,
            'horizon': [1] * 100,
            'actual': [-0.1] * 100,
            'weighted_ofi': [-1.0] * 100,
            'half_spread_pct': [0.0] * 100,
        })
        pnl = simulate_pnl(df, horizon=1)
        assert pnl['gross_pnl_pct'].values[0] > 0

    def test_hit_rate_range(self):
        rng = np.random.default_rng(42)
        df = pd.DataFrame({
            'scheme': ['s'] * 500,
            'horizon': [1] * 500,
            'actual': rng.normal(0, 1, 500),
            'weighted_ofi': rng.normal(0, 1, 500),
            'half_spread_pct': [0.01] * 500,
        })
        pnl = simulate_pnl(df, horizon=1)
        hr = pnl['hit_rate'].values[0]
        assert 0 <= hr <= 1


# ===================================================================
# pnl_by_stratum
# ===================================================================

class TestPnlByStratum:
    def test_unstratified(self):
        df = pd.DataFrame({
            'scheme': ['s'] * 50,
            'horizon': [1] * 50,
            'actual': [0.1] * 50,
            'weighted_ofi': [1.0] * 50,
            'half_spread_pct': [0.0] * 50,
        })
        result = pnl_by_stratum(df, horizon=1)
        assert len(result) == 1

    def test_stratified(self):
        rng = np.random.default_rng(42)
        n = 200
        df = pd.DataFrame({
            'scheme': ['s'] * n,
            'horizon': [1] * n,
            'actual': rng.normal(0, 0.1, n),
            'weighted_ofi': rng.normal(0, 1, n),
            'half_spread_pct': [0.01] * n,
            'time_of_day': (['open'] * 60 + ['midday'] * 80 + ['close'] * 60),
        })
        result = pnl_by_stratum(df, horizon=1, strata_col='time_of_day')
        assert 'stratum' in result.columns
        assert len(result) == 3


# ===================================================================
# Integration: build_prediction_frame (on synthetic data)
# ===================================================================

class TestBuildPredictionFrame:
    def test_basic_output(self):
        dd = _make_synthetic_daily_data(n_days=25, n_bins=50)
        specs = [
            {'name': 'equal_weight', 'type': 'baseline'},
            {'name': 'inverse_level', 'type': 'baseline'},
        ]
        df = build_prediction_frame(
            dd, specs, horizons=[1], min_train_days=20, verbose=False,
        )
        assert len(df) > 0
        expected = {'scheme', 'horizon', 'date', 'bin_idx', 'actual',
                    'predicted', 'hist_mean', 'weighted_ofi',
                    'half_spread_pct', 'bin_start_sec', 'time_of_day'}
        assert expected.issubset(df.columns)

    def test_schemes_present(self):
        dd = _make_synthetic_daily_data(n_days=25, n_bins=50)
        specs = [
            {'name': 'equal_weight', 'type': 'baseline'},
            {'name': 'inverse_level', 'type': 'baseline'},
        ]
        df = build_prediction_frame(
            dd, specs, horizons=[1], min_train_days=20, verbose=False,
        )
        assert set(df['scheme'].unique()) == {'equal_weight', 'inverse_level'}

    def test_custom_scheme(self):
        dd = _make_synthetic_daily_data(n_days=25, n_bins=50)
        code = (
            "def compute_weights(n_levels, **kwargs):\n"
            "    import numpy as np\n"
            "    return np.ones(n_levels) / n_levels\n"
        )
        specs = [{'name': 'custom_equal', 'type': 'custom', 'code': code}]
        df = build_prediction_frame(
            dd, specs, horizons=[1], min_train_days=20, verbose=False,
        )
        assert 'custom_equal' in df['scheme'].unique()

    def test_time_of_day_coverage(self):
        dd = _make_synthetic_daily_data(n_days=25, n_bins=390)
        specs = [{'name': 'equal_weight', 'type': 'baseline'}]
        df = build_prediction_frame(
            dd, specs, horizons=[1], min_train_days=20, verbose=False,
        )
        tods = set(df['time_of_day'].unique())
        assert tods == {'open', 'midday', 'close'}

    def test_multiple_horizons(self):
        dd = _make_synthetic_daily_data(n_days=25, n_bins=50)
        specs = [{'name': 'equal_weight', 'type': 'baseline'}]
        df = build_prediction_frame(
            dd, specs, horizons=[1, 5], min_train_days=20, verbose=False,
        )
        assert set(df['horizon'].unique()) == {1, 5}


# ===================================================================
# Integration: add_day_strata
# ===================================================================

class TestAddDayStrata:
    def test_columns_added(self):
        dd = _make_synthetic_daily_data(n_days=25, n_bins=50)
        specs = [{'name': 'equal_weight', 'type': 'baseline'}]
        df = build_prediction_frame(
            dd, specs, horizons=[1], min_train_days=20, verbose=False,
        )
        df = add_day_strata(df, dd, min_train_days=20)
        assert 'vol_quartile' in df.columns
        assert 'spread_quartile' in df.columns
        assert df['vol_quartile'].notna().all()


# ===================================================================
# Integration: compute_stratified_r2
# ===================================================================

class TestComputeStratifiedR2:
    def test_overall(self):
        df = _make_prediction_df(n=500, n_schemes=2)
        r2 = compute_stratified_r2(df)
        assert 'oos_r2' in r2.columns
        assert len(r2) == 2  # 2 schemes x 1 horizon

    def test_by_stratum(self):
        df = _make_prediction_df(n=500, n_schemes=2)
        r2 = compute_stratified_r2(df, 'time_of_day')
        assert 'stratum' in r2.columns

    def test_r2_finite(self):
        df = _make_prediction_df(n=500, n_schemes=2)
        r2 = compute_stratified_r2(df)
        assert r2['oos_r2'].apply(np.isfinite).all()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
