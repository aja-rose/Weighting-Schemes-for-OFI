from __future__ import annotations

from copy import deepcopy

import numpy as np

from ..config import SIGNAL_TYPES, SIGNAL_IDX
from ..data.split import DataSplit
from ..schemes.base import WeightingScheme
from .ols import ols_fit_multi, ols_predict_multi
from .approach_a import _get_returns


def expanding_window_predictions(
    split: DataSplit,
    scheme: WeightingScheme,
    return_type: str = "contemp",
    refit_every_n_days: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expanding-window OOS predictions for validation observations.

    Starts with the full training set, then expands through validation
    re-fitting every refit_every_n_days. Returns (actuals, predictions)
    aligned with each validation observation.
    """
    train = split.train
    val = split.val

    ret_train = _get_returns(train, return_type)
    ret_val = _get_returns(val, return_type)
    if ret_train is None or ret_val is None:
        return np.array([]), np.array([])

    val_dates = sorted(set(val.dates))
    n_val = len(ret_val)
    all_preds = np.full(n_val, np.nan)

    dates_arr = np.array(val.dates)

    for chunk_start in range(0, len(val_dates), refit_every_n_days):
        chunk_end = min(chunk_start + refit_every_n_days, len(val_dates))
        chunk_dates = set(val_dates[chunk_start:chunk_end])
        chunk_mask = np.array([d in chunk_dates for d in val.dates])

        if chunk_start > 0:
            prev_dates = set(val_dates[:chunk_start])
            prev_mask = np.array([d in prev_dates for d in val.dates])
            exp_z_ofi = np.concatenate([train.z_ofi, val.z_ofi[prev_mask]])
            exp_ret = np.concatenate([ret_train, ret_val[prev_mask]])
            exp_bid = np.concatenate([train.avg_bid_sizes, val.avg_bid_sizes[prev_mask]])
            exp_ask = np.concatenate([train.avg_ask_sizes, val.avg_ask_sizes[prev_mask]])
        else:
            exp_z_ofi = train.z_ofi
            exp_ret = ret_train
            exp_bid = train.avg_bid_sizes
            exp_ask = train.avg_ask_sizes

        valid_tr = ~np.isnan(exp_ret)
        chunk_ret = ret_val[chunk_mask]
        valid_ev = ~np.isnan(chunk_ret)

        if np.sum(valid_tr) < 10 or np.sum(valid_ev) == 0:
            continue

        signals_tr = np.zeros((int(np.sum(valid_tr)), 3))
        signals_ev = np.zeros((int(np.sum(valid_ev)), 3))

        for sig_name in SIGNAL_TYPES:
            j = SIGNAL_IDX[sig_name]
            s = deepcopy(scheme)
            z_tr_j = exp_z_ofi[valid_tr, j, :]
            z_ev_j = val.z_ofi[chunk_mask][valid_ev, j, :]

            try:
                s.fit(z_tr_j, returns=exp_ret[valid_tr],
                      bid_sizes=exp_bid[valid_tr],
                      ask_sizes=exp_ask[valid_tr])
                signals_tr[:, j] = s.transform(z_tr_j)
                signals_ev[:, j] = s.transform(z_ev_j)
            except Exception:
                return np.array([]), np.array([])

        beta = ols_fit_multi(signals_tr, exp_ret[valid_tr])
        preds = ols_predict_multi(signals_ev, beta)

        chunk_indices = np.where(chunk_mask)[0]
        valid_indices = chunk_indices[valid_ev]
        all_preds[valid_indices] = preds

    return ret_val, all_preds
