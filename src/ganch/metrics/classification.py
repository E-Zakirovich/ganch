"""
classification.py
~~~~~~~~~~~~~~~~~

Classification metrics. Every function takes (y_true, y_pred) as class
labels (e.g. [0, 2, 1] or ["cat", "dog"]) and returns one number.
For multi-label, pass 0/1 matrices: accuracy is then the share of
correct labels.
"""

import numpy as np


def accuracy(y_true, y_pred) -> float:
    """Share of correct predictions."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def _per_class(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    classes = np.unique(np.concatenate([y_true, y_pred]))
    precisions, recalls = [], []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c)) # true positives
        fp = np.sum((y_pred == c) & (y_true != c)) # false positives
        fn = np.sum((y_pred != c) & (y_true == c)) # false negatives
        precisions.append(tp / (tp + fp) if tp + fp > 0 else 0.0)
        recalls.append(tp / (tp + fn) if tp + fn > 0 else 0.0)
    return np.array(precisions), np.array(recalls)


def precision(y_true, y_pred) -> float:
    """Macro precision: of everything predicted as a class, how much was right (averaged over classes)."""
    p, _ = _per_class(y_true, y_pred)
    return float(p.mean())


def recall(y_true, y_pred) -> float:
    """Macro recall: of everything really in a class, how much was found (averaged over classes)."""
    _, r = _per_class(y_true, y_pred)
    return float(r.mean())


def f1(y_true, y_pred) -> float:
    """Macro F1: balance of precision and recall, averaged over classes."""
    p, r = _per_class(y_true, y_pred)
    scores = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0.0)
    return float(scores.mean())