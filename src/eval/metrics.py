import numpy as np


def campbell_thompson_oos_r2(
    actuals: np.ndarray,
    predictions: np.ndarray,
    historical_means: np.ndarray,
) -> float:
    """
    Campbell-Thompson (2008) OOS R²: 1 - SS_model / SS_null
    where SS_null uses the expanding historical mean from training data,
    not the ex-post sample mean.
    """
    ss_model = np.sum((actuals - predictions) ** 2)
    ss_null = np.sum((actuals - historical_means) ** 2)
    if ss_null == 0:
        return np.nan
    return 1.0 - ss_model / ss_null


def in_sample_r2(actuals: np.ndarray, predictions: np.ndarray) -> float:
    """Standard R²: 1 - SS_res / SS_tot."""
    ss_res = np.sum((actuals - predictions) ** 2)
    ss_tot = np.sum((actuals - actuals.mean()) ** 2)
    if ss_tot == 0:
        return np.nan
    return 1.0 - ss_res / ss_tot
