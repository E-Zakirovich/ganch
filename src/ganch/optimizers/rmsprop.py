"""
rmsprop.py
~~~~~~~~~~

RMSprop. Keeps a running average of squared gradients for every parameter
and divides the step by its square root, so every weight gets its own
step size:
s = rho * s + (1 - rho) * grad ^ 2
param = param - lr * grad / (sqrt(s) + eps)
"""

import numpy as np
from .optimizer import Optimizer

class RMSprop(Optimizer):

    def __init__(self, lr : float = 0.001, rho : float = 0.9, eps : float = 1e-8):
        super().__init__(lr)
        self.rho : float = rho # how much of the old average is kept
        self.eps : float = eps # avoids division by zero
        self.square_avg : dict = {}

    def update(self, i : int, param : np.ndarray, grad : np.ndarray) -> None:
        if i not in self.square_avg:
            self.square_avg[i] = np.zeros_like(param)
        self.square_avg[i] = self.rho * self.square_avg[i] + (1 - self.rho) * grad ** 2
        param -= self.lr * grad / (np.sqrt(self.square_avg[i]) + self.eps)