"""
regression.py
~~~~~~~~~~~~~

Regression metrics. Every function takes (y_true, y_pred) as real values
(same shape) and returns one number.
"""

import numpy as np


def mae(y_true, y_pred) -> float:
    """Mean absolute error: average size of the mistake, in the target's units."""
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def mse(y_true, y_pred) -> float:
    """Mean squared error."""
    return float(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error: like MAE, but punishes big mistakes more."""
    return float(np.sqrt(mse(y_true, y_pred)))


def r2(y_true, y_pred) -> float:
    """R squared: 1.0 = perfect, 0.0 = no better than always predicting the mean."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0