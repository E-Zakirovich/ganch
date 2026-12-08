"""
sgd.py
~~~~~~

Plain (mini-batch) gradient descent. The simplest optimizer:
param = param - lr * grad
"""

import numpy as np
from .optimizer import Optimizer

class SGD(Optimizer):

    def __init__(self, lr : float = 0.01):
        super().__init__(lr)

    def update(self, i : int, param : np.ndarray, grad : np.ndarray) -> None:
        param -= self.lr * grad # -= updates in place, the layer sees the change