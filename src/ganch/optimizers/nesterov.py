"""
nesterov.py
~~~~~~~~~~~

Nesterov accelerated gradient. Like momentum, but it "looks ahead" in the
direction of the velocity. This version only needs the current gradient
(the same reformulation PyTorch uses):
v = beta * v + grad
param = param - lr * (grad + beta * v)
"""

import numpy as np
from .optimizer import Optimizer

class Nesterov(Optimizer):

    def __init__(self, lr : float = 0.01, beta : float = 0.9):
        super().__init__(lr)
        self.beta : float = beta
        self.velocity : dict = {}

    def update(self, i : int, param : np.ndarray, grad : np.ndarray) -> None:
        if i not in self.velocity:
            self.velocity[i] = np.zeros_like(param)
        self.velocity[i] = self.beta * self.velocity[i] + grad
        param -= self.lr * (grad + self.beta * self.velocity[i])