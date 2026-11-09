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


def find_lowest_cost_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    false_negative_cost: float = 100.0,
    false_positive_cost: float = 5.0,
    grid_size: int = 501,
) -> ThresholdResult:
    """Estimate a business threshold using out-of-fold probabilities only."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)

    best: ThresholdResult | None = None
    for threshold in np.linspace(0.0, 1.0, grid_size):
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
        cost = false_negative_cost * fn + false_positive_cost * fp
        result = ThresholdResult(
            threshold=float(threshold),
            total_cost=float(cost),
            false_positives=int(fp),
            false_negatives=int(fn),
            true_positives=int(tp),
            true_negatives=int(tn),
        )
        if best is None or result.total_cost < best.total_cost:
            best = result

    if best is None:
        raise RuntimeError("Threshold search failed.")
    return best
