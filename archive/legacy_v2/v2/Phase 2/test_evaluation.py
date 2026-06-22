"""
Tests for Phase 2 evaluation framework.

Run with:
    cd "Phase 2"
    python3 -m pytest test_evaluation.py -v
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from evaluation import (
    ols_fit,
    ols_predict,
    campbell_thompson_oos_r2,
    tune_lambda,
    expanding_window_evaluate,
)
from time_aggregation import (
    aggregate_day_to_minutes,
    discover_trading_days,
    MARKET_OPEN_SEC,
    MARKET_CLOSE_SEC,
)

RNG = np.random.default_rng(42)
N_LEVELS = 10


# ---------------------------------------------------------------------------
# OLS
# ---------------------------------------------------------------------------

class TestOLS:
    def test_perfect_linear(self):
        X = np.arange(100, dtype=float)
        y = 3.0 + 2.0 * X
        alpha, beta = ols_fit(X, y)
        assert np.isclose(alpha, 3.0, atol=1e-10)
        assert np.isclose(beta, 2.0, atol=1e-10)

    def test_predict(self):
        preds = ols_predict(np.array([1.0, 2.0, 3.0]), 1.0, 0.5)
        assert np.allclose(preds, [1.5, 2.0, 2.5])

    def test_noisy_fit(self):
        X = RNG.uniform(0, 10, 1000)
        y = 5.0 + 1.5 * X + RNG.normal(0, 0.1, 1000)
        alpha, beta = ols_fit(X, y)
        assert np.isclose(alpha, 5.0, atol=0.1)
        assert np.isclose(beta, 1.5, atol=0.05)

    def test_tiny_data_returns_zeros(self):
        alpha, beta = ols_fit(np.array([1.0]), np.array([2.0]))
        assert alpha == 0.0 and beta == 0.0


# ---------------------------------------------------------------------------
# Campbell-Thompson OOS R-squared
# ---------------------------------------------------------------------------

class TestCampbellThompsonR2:
    def test_perfect_predictions(self):
        actuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        preds = actuals.copy()
        hist_means = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
        r2 = campbell_thompson_oos_r2(actuals, preds, hist_means)
        assert np.isclose(r2, 1.0)

    def test_no_skill_matches_hist_mean(self):
        actuals = np.array([1.0, 2.0, 3.0, 4.0])
        hist_means = np.array([0.8, 1.5, 2.0, 2.5])
        r2 = campbell_thompson_oos_r2(actuals, hist_means, hist_means)
        assert np.isclose(r2, 0.0)

    def test_negative_r2(self):
        actuals = np.array([1.0, 2.0, 3.0])
        preds = np.array([10.0, 20.0, 30.0])
        hist_means = np.array([1.5, 1.8, 2.0])
        r2 = campbell_thompson_oos_r2(actuals, preds, hist_means)
        assert r2 < 0

    def test_constant_actuals_returns_nan(self):
        actuals = np.array([5.0, 5.0, 5.0])
        preds = np.array([5.0, 5.0, 5.0])
        hist_means = np.array([5.0, 5.0, 5.0])
        r2 = campbell_thompson_oos_r2(actuals, preds, hist_means)
        assert np.isnan(r2)


# ---------------------------------------------------------------------------
# Lambda tuning
# ---------------------------------------------------------------------------

class TestTuneLambda:
    def test_returns_valid_lambda(self):
        n = 1000
        ofi = RNG.normal(0, 1, (n, N_LEVELS))
        rets = 0.01 * ofi[:, 0] + RNG.normal(0, 0.1, n)
        lam = tune_lambda(ofi, rets, N_LEVELS)
        assert 0 < lam < 10

    def test_small_data_returns_default(self):
        ofi = RNG.normal(0, 1, (30, N_LEVELS))
        rets = RNG.normal(0, 0.1, 30)
        lam = tune_lambda(ofi, rets, N_LEVELS)
        assert lam == 0.3

    def test_prefers_low_lambda_when_all_levels_informative(self):
        n = 2000
        ofi = RNG.normal(0, 1, (n, N_LEVELS))
        rets = 0.01 * ofi.mean(axis=1) + RNG.normal(0, 0.05, n)
        lam = tune_lambda(ofi, rets, N_LEVELS)
        assert lam <= 0.3


# ---------------------------------------------------------------------------
# Calendar-time aggregation
# ---------------------------------------------------------------------------

class TestAggregation:
    @pytest.fixture(scope="class")
    def real_day_df(self):
        import importlib.util
        loader_path = os.path.join(
            os.path.dirname(__file__), "..", "Phase 0", "data_loader.py",
        )
        data_dir = os.path.join(
            os.path.dirname(__file__), "..", "LOBSTER_Sample",
            "_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10",
        )
        msg = os.path.join(
            data_dir, "PSA_2016-01-28_24900000_57900000_message_10.csv",
        )
        book = os.path.join(
            data_dir, "PSA_2016-01-28_24900000_57900000_orderbook_10.csv",
        )
        if not os.path.exists(msg):
            pytest.skip("LOBSTER data not found")
        spec = importlib.util.spec_from_file_location("data_loader", loader_path)
        dl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dl)
        return dl.load_lobster_day(msg, book)

    def test_produces_up_to_390_bins(self, real_day_df):
        binned = aggregate_day_to_minutes(real_day_df)
        assert 0 < len(binned) <= 390

    def test_has_required_columns(self, real_day_df):
        binned = aggregate_day_to_minutes(real_day_df)
        required = [
            'mid_price', 'OFI_1', 'OFI_10', 'bid_size_1',
            'ask_size_1', 'return_1', 'return_5', 'return_10',
        ]
        for col in required:
            assert col in binned.columns, f"Missing: {col}"

    def test_returns_nan_at_end(self, real_day_df):
        binned = aggregate_day_to_minutes(real_day_df)
        valid = binned['mid_price'].dropna()
        last_valid = valid.index[-1]
        assert np.isnan(binned.loc[last_valid, 'return_1'])

    def test_mid_prices_reasonable(self, real_day_df):
        binned = aggregate_day_to_minutes(real_day_df)
        valid = binned['mid_price'].dropna()
        assert valid.min() > 100
        assert valid.max() < 500

    def test_returns_are_percentage(self, real_day_df):
        binned = aggregate_day_to_minutes(real_day_df)
        rets = binned['return_1'].dropna()
        assert rets.abs().max() < 5.0, "1-min returns should be < 5%"


# ---------------------------------------------------------------------------
# Discover trading days
# ---------------------------------------------------------------------------

class TestDiscoverDays:
    def test_finds_psa_days(self):
        data_dir = os.path.join(
            os.path.dirname(__file__), "..", "LOBSTER_Sample",
            "_data_dwn_32_321__PSA_2016-01-01_2016-12-31_10",
        )
        if not os.path.exists(data_dir):
            pytest.skip("LOBSTER data not found")
        days = discover_trading_days(data_dir)
        assert len(days) > 200
        assert all(len(d) == 3 for d in days)
        assert days[0][0] < days[-1][0]


# ---------------------------------------------------------------------------
# Expanding-window evaluation (synthetic smoke test)
# ---------------------------------------------------------------------------

class TestExpandingWindow:
    @staticmethod
    def make_synthetic_daily_data(n_days=30, bins_per_day=50, seed=42):
        rng = np.random.default_rng(seed)
        daily_data = {}
        for d in range(n_days):
            date = f"2016-01-{d + 1:02d}"
            ofi = rng.normal(
                0, np.linspace(200, 100, N_LEVELS), (bins_per_day, N_LEVELS),
            )
            bid = rng.exponential(
                np.linspace(200, 800, N_LEVELS), (bins_per_day, N_LEVELS),
            )
            ask = rng.exponential(
                np.linspace(200, 800, N_LEVELS), (bins_per_day, N_LEVELS),
            )
            mid = 250.0 + rng.normal(0, 0.01, bins_per_day).cumsum()

            data = {'mid_price': mid, 'spread': rng.uniform(0.01, 0.02, bins_per_day)}
            for k in range(N_LEVELS):
                data[f'OFI_{k + 1}'] = ofi[:, k]
                data[f'bid_size_{k + 1}'] = bid[:, k]
                data[f'ask_size_{k + 1}'] = ask[:, k]

            data['return_1'] = 0.001 * ofi[:, 0] + rng.normal(0, 0.05, bins_per_day)
            data['return_5'] = 0.0005 * ofi[:, 0] + rng.normal(0, 0.1, bins_per_day)
            data['return_10'] = 0.0003 * ofi[:, 0] + rng.normal(0, 0.15, bins_per_day)

            for h in [1, 5, 10]:
                data[f'return_{h}'][-h:] = np.nan

            daily_data[date] = pd.DataFrame(data)
        return daily_data

    def test_static_schemes_produce_valid_r2(self):
        dd = self.make_synthetic_daily_data()
        results = expanding_window_evaluate(
            dd,
            schemes=['equal_weight', 'inverse_level'],
            horizons=[1],
            min_train_days=10,
            verbose=False,
        )
        for s in ['equal_weight', 'inverse_level']:
            r2 = results['oos_r2'][s][1]
            assert np.isfinite(r2), f"{s}: R2 is not finite"

    def test_all_schemes_run(self):
        dd = self.make_synthetic_daily_data()
        results = expanding_window_evaluate(
            dd,
            horizons=[1],
            min_train_days=10,
            verbose=False,
        )
        for s in results['oos_r2']:
            r2 = results['oos_r2'][s][1]
            assert np.isfinite(r2), f"{s}: R2 is not finite"

    def test_predictions_collected(self):
        dd = self.make_synthetic_daily_data()
        results = expanding_window_evaluate(
            dd,
            schemes=['equal_weight'],
            horizons=[1],
            min_train_days=10,
            verbose=False,
        )
        preds = results['predictions']['equal_weight'][1]
        assert len(preds) > 0
        assert all(len(t) == 3 for t in preds)

    def test_weights_logged(self):
        dd = self.make_synthetic_daily_data()
        results = expanding_window_evaluate(
            dd,
            schemes=['inverse_level'],
            horizons=[1],
            min_train_days=10,
            verbose=False,
        )
        wlog = results['weights']['inverse_level']
        assert len(wlog) > 0
        for w in wlog.values():
            assert w.shape == (N_LEVELS,)
            assert np.isclose(w.sum(), 1.0, atol=1e-8)

    def test_too_few_days_raises(self):
        dd = self.make_synthetic_daily_data(n_days=5)
        with pytest.raises(ValueError, match="Need >= "):
            expanding_window_evaluate(
                dd, schemes=['equal_weight'], horizons=[1],
                min_train_days=10, verbose=False,
            )

    def test_multiple_horizons(self):
        dd = self.make_synthetic_daily_data()
        results = expanding_window_evaluate(
            dd,
            schemes=['equal_weight'],
            horizons=[1, 5, 10],
            min_train_days=10,
            verbose=False,
        )
        for h in [1, 5, 10]:
            assert h in results['oos_r2']['equal_weight']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
