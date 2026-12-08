"""
momentum.py
~~~~~~~~~~~

Gradient descent with momentum. Keeps a running "velocity" for every
parameter, so steps keep moving in directions the gradient keeps pointing to:
v = beta * v + grad
param = param - lr * v
"""

import numpy as np
from .optimizer import Optimizer

class Momentum(Optimizer):

    def __init__(self, lr : float = 0.01, beta : float = 0.9):
        super().__init__(lr)
        self.beta : float = beta # how much of the old velocity is kept
        self.velocity : dict = {} # one velocity array per parameter

    def update(self, i : int, param : np.ndarray, grad : np.ndarray) -> None:
        if i not in self.velocity:
            self.velocity[i] = np.zeros_like(param)
        self.velocity[i] = self.beta * self.velocity[i] + grad
        param -= self.lr * self.velocity[i]