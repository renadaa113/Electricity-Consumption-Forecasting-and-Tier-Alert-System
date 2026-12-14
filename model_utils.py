"""
model_utils.py
this module must be importable wherever model.joblib is loaded (keep it next to features.py).
"""

import joblib
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

REL_FLOOR_KWH = 30.0


class BlendRegressor(BaseEstimator, RegressorMixin):

    def __init__(self, base=None, w_naive=0.5, cols=None):
        self.base = base
        self.w_naive = w_naive
        self.cols = cols  # columns given to the base model (None = all)

    def fit(self, X, y):
        self.base_ = clone(self.base)
        self.base_.fit(X if self.cols is None else X[self.cols], y)
        return self

    def predict(self, X):
        base_pred = self.base_.predict(X if self.cols is None else X[self.cols])
        pred = self.w_naive * X["lag_1"].to_numpy() + (1 - self.w_naive) * base_pred
        return np.clip(pred, 0, None)  # consumption cannot be negative


def load_bundle(path="model.joblib"):
    return joblib.load(path)


def predict_kwh(bundle, X):
    """Predict next-month kWh for a DataFrame X made by features.py."""
    return bundle["model"].predict(X[bundle["feature_cols"]])


def relative_residuals(actual, pred):
    """(actual - pred) / max(pred, REL_FLOOR_KWH). Positive = real use was higher."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return (actual - pred) / np.maximum(pred, REL_FLOOR_KWH)


def prob_exceed(pred, threshold, rel_residuals):
    """Empirical P(actual kWh > threshold) given a point prediction.

    actual ~= pred + r * max(pred, REL_FLOOR_KWH), with r drawn from the
    out-of-sample relative residuals saved in the bundle.
    """
    pred = float(pred)
    scale = max(pred, REL_FLOOR_KWH)
    needed = (threshold - pred) / scale
    return float(np.mean(np.asarray(rel_residuals) > needed))