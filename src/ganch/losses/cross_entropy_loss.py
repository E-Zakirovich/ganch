"""
cross_entropy_loss.py
~~~~~~~~~~~~~~~~~~~~~~

Cross entropy loss is very important for classification projects. 
Basically, inside  of this file I am  going  to make binary cross 
entropy  loss for  binary  classification and cathegorical  cross
entropy loss for cathegorical entropy loss.
"""

import numpy as np
from .loss import Loss

class BCE(Loss):
    """
    Binary cross entropy. Use with a sigmoid output layer, for binary (1 output)
    and multi-label (K outputs) classification. y_true holds 0s and 1s.
    Loss = -[y * log(p) + (1 - y) * log(1 - p)], summed over outputs, mean over batch.
    """

    def __init__(self, eps : float = 1e-12):
        self.eps = eps # keeps log away from log(0)

    def forward(self, y_true : np.ndarray, y_pred : np.ndarray) -> float:
        self.y_true = y_true # saved for backward
        self.y_pred = y_pred # saved for backward
        p : np.ndarray = np.clip(y_pred, self.eps, 1 - self.eps)
        per_sample : np.ndarray = -np.sum(y_true * np.log(p) + (1 - y_true) * np.log(1 - p), axis=1)
        return float(np.mean(per_sample))

    def backward(self) -> np.ndarray:
        # sigmoid + BCE together give dZ = y_pred - y_true (no / B, the layer divides)
        return self.y_pred - self.y_true


class CCE(Loss):
    """
    Categorical cross entropy. Use with a softmax output layer, for multi-class
    classification. y_true must be one-hot (exactly one 1 in each row).
    Loss = -sum(y * log(p)) for each sample, mean over batch.
    """

    def __init__(self, eps : float = 1e-12):
        self.eps = eps # keeps log away from log(0)

    def forward(self, y_true : np.ndarray, y_pred : np.ndarray) -> float:
        self.y_true = y_true # saved for backward
        self.y_pred = y_pred # saved for backward
        p : np.ndarray = np.clip(y_pred, self.eps, 1.0)
        per_sample : np.ndarray = -np.sum(y_true * np.log(p), axis=1)
        return float(np.mean(per_sample))

    def backward(self) -> np.ndarray:
        # softmax + CCE together give dZ = y_pred - y_true (no / B, the layer divides)
        return self.y_pred - self.y_true