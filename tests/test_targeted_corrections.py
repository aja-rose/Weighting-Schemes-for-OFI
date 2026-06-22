from dataclasses import replace

import numpy as np

from src.data.split import DataSplit
from src.data.standardize import StandardizedFeatures
from src.eval.approach_a import evaluate_approach_a
from src.eval.ols import ols_fit_multi, ols_predict_multi
from src.schemes.base import WeightingScheme
from src.schemes.tier0 import EqualWeight
from src.schemes.tier1 import PowerLawDecay
from src.schemes.tier_d import PLSWeighting


def _features(z_ofi, returns):
    n = len(returns)
    return StandardizedFeatures(
        dates=["2016-01-04"] * n,
        bucket_indices=np.arange(n),
        z_ofi=z_ofi,
        raw_ofi=z_ofi.copy(),
        contemp_returns=returns,
        forward_returns=np.full(n, np.nan),
        clcl=None,
        clop=None,
        tm_opcl=None,
        avg_bid_sizes=np.ones((n, z_ofi.shape[2])),
        avg_ask_sizes=np.ones((n, z_ofi.shape[2])),
        spread_avg=np.ones(n),
        mid_price=np.ones(n),
        bucket_size="1min",
        zscore_window=5,
    )


def _split(z_train, r_train, z_val, r_val):
    train = _features(z_train, r_train)
    val = _features(z_val, r_val)
    test = replace(val)
    return DataSplit(
        train=train,
        val=val,
        test=test,
        train_dates=["2016-01-04"],
        val_dates=["2016-01-05"],
        test_dates=["2016-01-06"],
    )


def test_tier1_selection_scores_fixed_training_fit(monkeypatch):
    rng = np.random.default_rng(19)
    z = rng.normal(size=(50, 2))
    z[:40, 1] = rng.normal(size=40)
    returns = np.empty(50)
    returns[:40] = 1.5 + 2.0 * z[:40, 0]
    returns[40:] = 1.5 + 2.0 * z[40:, 0]

    monkeypatch.setattr(PowerLawDecay, "_ALPHA_GRID", np.array([1.0, 2.0]))
    monkeypatch.setattr(
        PowerLawDecay,
        "_weights_for_alpha",
        staticmethod(lambda alpha, _: np.array([1.0, 0.0]) if alpha == 1.0
                     else np.array([0.0, 1.0])),
    )

    calls = 0
    original_lstsq = np.linalg.lstsq

    def counting_lstsq(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_lstsq(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", counting_lstsq)
    scheme = PowerLawDecay(n_levels=2)
    scheme.fit(z, returns)

    assert scheme.alpha_ == 1.0
    assert calls == 2


class _NonlinearTransform(WeightingScheme):
    name = "nonlinear_transform_test"

    def fit(self, z_ofi_j, returns=None, bid_sizes=None, ask_sizes=None):
        pass

    def get_weights(self):
        return np.zeros(2)

    def transform(self, z_ofi_j):
        return z_ofi_j[:, 0] ** 2 + 0.5 * z_ofi_j[:, 1]


def test_evaluate_approach_a_uses_transform():
    rng = np.random.default_rng(3)
    z_train = rng.normal(size=(80, 3, 2))
    z_val = rng.normal(size=(30, 3, 2))

    def signals(z):
        return np.column_stack([
            z[:, j, 0] ** 2 + 0.5 * z[:, j, 1] for j in range(3)
        ])

    beta = np.array([0.2, 0.7, -0.4, 0.9])
    r_train = ols_predict_multi(signals(z_train), beta)
    r_val = ols_predict_multi(signals(z_val), beta)

    result = evaluate_approach_a(
        _split(z_train, r_train, z_val, r_val),
        _NonlinearTransform(),
    )

    np.testing.assert_allclose(result.predictions, r_val, atol=1e-10)


def test_pls_multicomponent_transform_matches_fitted_prediction():
    rng = np.random.default_rng(11)
    z = rng.normal(size=(120, 4))
    returns = 0.8 * z[:, 0] - 0.5 * z[:, 1] + 0.3 * z[:, 2] * z[:, 3]
    scheme = PLSWeighting(n_components=2, n_levels=4)
    scheme._D_CANDIDATES = [2]
    scheme.fit(z, returns)

    assert scheme.best_d_ == 2
    np.testing.assert_allclose(
        scheme.transform(z),
        scheme._pls_model.predict(z).ravel(),
    )
    expected_direction = scheme._pls_model.coef_.reshape(-1).copy()
    expected_direction /= np.sum(np.abs(expected_direction))
    np.testing.assert_allclose(scheme.get_weights(), expected_direction)


def test_equal_weight_behavior_is_unchanged():
    rng = np.random.default_rng(7)
    z_train = rng.normal(size=(60, 3, 2))
    z_val = rng.normal(size=(20, 3, 2))
    r_train = rng.normal(size=60)
    r_val = rng.normal(size=20)
    split = _split(z_train, r_train, z_val, r_val)

    result = evaluate_approach_a(split, EqualWeight(n_levels=2))
    w = np.array([0.5, 0.5])
    train_signals = np.column_stack([z_train[:, j, :] @ w for j in range(3)])
    val_signals = np.column_stack([z_val[:, j, :] @ w for j in range(3)])
    expected_beta = ols_fit_multi(train_signals, r_train)
    expected_predictions = ols_predict_multi(val_signals, expected_beta)

    np.testing.assert_allclose(result.beta, expected_beta)
    np.testing.assert_allclose(result.predictions, expected_predictions)
