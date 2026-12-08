"""
loss.py
~~~~~~~

Base class for every loss function. Each loss must have forward and
backward methods. forward returns one number (the loss of the batch),
backward returns the first gradient for the model.
"""

import numpy as np

class Loss:

    def forward(self, y_true : np.ndarray, y_pred : np.ndarray) -> float:
        raise NotImplementedError # each loss writes its own forward

    def backward(self) -> np.ndarray:
        raise NotImplementedError # each loss writes its own backward