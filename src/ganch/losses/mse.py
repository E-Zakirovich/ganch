"""
mse.py
~~~~~~

Mean squared error loss for regression projects. Use it with a linear
output layer. y_true and y_pred have the same (batch, outputs) shape.
"""

import numpy as np
from .loss import Loss

class MSE(Loss):
    """
    Mean squared error. Loss = (y_pred - y_true) ^ 2, summed over outputs,
    mean over batch. Gradient = 2 * (y_pred - y_true).
    """

    def forward(self, y_true : np.ndarray, y_pred : np.ndarray) -> float:
        self.y_true = y_true # saved for backward
        self.y_pred = y_pred # saved for backward
        per_sample : np.ndarray = np.sum((y_pred - y_true) ** 2, axis=1)
        return float(np.mean(per_sample))

    def backward(self) -> np.ndarray:
        # linear output: dZ = dA, so this goes straight into the last layer (no / B, the layer divides)
        return 2 * (self.y_pred - self.y_true)