from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.metrics import confusion_matrix


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    total_cost: float
    false_positives: int
    false_negatives: int
    true_positives: int
    true_negatives: int


def validate_scores(y_true, probabilities):
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or not len(y):
        raise ValueError('Labels and scores must be nonempty, one-dimensional, equal-length arrays.')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Labels must be binary 0/1.')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Scores must be finite and in [0, 1].')
    return y.astype(int), p


def evaluate_threshold(y_true, probabilities, threshold, false_negative_cost=100.0, false_positive_cost=5.0):
    y, p = validate_scores(y_true, probabilities)
    if not np.isfinite([threshold, false_negative_cost, false_positive_cost]).all():
        raise ValueError('Threshold and costs must be finite.')
    if false_negative_cost < 0 or false_positive_cost < 0:
        raise ValueError('Costs must be nonnegative.')
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    return ThresholdResult(float(threshold), float(fn * false_negative_cost + fp * false_positive_cost),
                           int(fp), int(fn), int(tp), int(tn))


def find_lowest_cost_threshold(y_true, probabilities, false_negative_cost=100.0,
                               false_positive_cost=5.0, grid_size=None):
    """Exact selection on development predictions; evaluate on untouched holdout.

    Equal scores are handled together; the all-negative decision is included.
    Selection cost is not an unbiased estimate of future cost. ``grid_size``
    remains accepted for older callers but is not used by this exact algorithm.
    """
    y, p = validate_scores(y_true, probabilities)
    if not np.isfinite([false_negative_cost, false_positive_cost]).all():
        raise ValueError('Costs must be finite.')
    if false_negative_cost < 0 or false_positive_cost < 0:
        raise ValueError('Costs must be nonnegative.')
    order = np.argsort(-p, kind='stable')
    ys, ps = y[order], p[order]
    ends = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    cum = np.cumsum(ys)[ends]
    tp = np.r_[0, cum]
    fp = np.r_[0, (ends + 1) - cum]
    fn = int(y.sum()) - tp
    tn = int((1 - y).sum()) - fp
    thresholds = np.r_[np.nextafter(ps[0], np.inf), ps[ends]]
    costs = fn * false_negative_cost + fp * false_positive_cost
    best = int(np.argmin(costs))
    return ThresholdResult(float(thresholds[best]), float(costs[best]), int(fp[best]),
                           int(fn[best]), int(tp[best]), int(tn[best]))
