"""Prediction range ("the real value will probably be between X and Y").

Uses the same idea as model_utils.prob_exceed: the real consumption is roughly
    prediction + r * max(prediction, REL_FLOOR_KWH)
where r is one of the saved out-of-sample relative errors (bundle["rel_residuals"]).
The range is simply the 10th and 90th percentile of those errors, so about 80% of the
real readings should land inside it. The dashboard shows how often that is true.
"""
import numpy as np

from model_utils import REL_FLOOR_KWH

CONFIDENCE = 0.8


def prediction_range(pred, rel_residuals, confidence=CONFIDENCE):
    """Return (low, high) in kWh, or (None, None) when no range can be given."""
    if pred is None or rel_residuals is None or len(rel_residuals) == 0:
        return None, None
    tail = (1 - confidence) / 2
    q_low, q_high = np.quantile(np.asarray(rel_residuals, float), [tail, 1 - tail])
    scale = max(float(pred), REL_FLOOR_KWH)
    low = max(0.0, float(pred) + float(q_low) * scale)
    high = max(0.0, float(pred) + float(q_high) * scale)
    return round(low, 1), round(high, 1)
