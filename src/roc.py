from __future__ import annotations

import numpy as np


def roc_metrics(labels, scores):
    """Group equal scores before ROC evaluation; EER linearly interpolates.

    AUC is a fraction; EER and TAR are percentages.  TAR at a fixed FAR uses
    only attainable thresholds and does not interpolate across a tied block.
    These are evaluation operating points, not deployment-calibrated thresholds.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape or not len(labels):
        raise ValueError("labels and scores must be nonempty aligned vectors")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("binary labels and finite scores are required")
    labels = labels.astype(np.int8)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("both classes are required")
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores) != 0), len(scores) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    fp = (ends + 1) - tp
    tpr = np.r_[0.0, tp / positives]
    fpr = np.r_[0.0, fp / negatives]
    fnr = 1.0 - tpr
    difference = fpr - fnr
    upper = int(np.searchsorted(difference, 0.0))
    if difference[upper] == 0:
        eer = fpr[upper]
    else:
        lower = upper - 1
        fraction = -difference[lower] / (difference[upper] - difference[lower])
        eer = fpr[lower] + fraction * (fpr[upper] - fpr[lower])
    output = {
        "auc": float(np.trapz(tpr, fpr)),
        "eer": float(100.0 * eer),
        "unique_scores": int(len(ends)),
        "pairs": int(len(scores)),
    }
    for far in (0.1, 0.01, 0.001):
        output[f"tar_at_far_{far:g}"] = float(100.0 * tpr[fpr <= far].max())
    return output
