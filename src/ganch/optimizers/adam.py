"""
adam.py
~~~~~~~

Adam = momentum + RMSprop, with bias correction for the first steps:
m = beta1 * m + (1 - beta1) * grad          (average gradient)
v = beta2 * v + (1 - beta2) * grad ^ 2      (average squared gradient)
m_hat = m / (1 - beta1 ^ t),  v_hat = v / (1 - beta2 ^ t)
param = param - lr * m_hat / (sqrt(v_hat) + eps)
"""

import numpy as np
from .optimizer import Optimizer

class Adam(Optimizer):

    def __init__(self, lr : float = 0.001, beta1 : float = 0.9, beta2 : float = 0.999, eps : float = 1e-8):
        super().__init__(lr)
        self.beta1 : float = beta1
        self.beta2 : float = beta2
        self.eps : float = eps
        self.m : dict = {}
        self.v : dict = {}

    def update(self, i : int, param : np.ndarray, grad : np.ndarray) -> None:
        if i not in self.m:
            self.m[i] = np.zeros_like(param)
            self.v[i] = np.zeros_like(param)
        self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
        self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad ** 2
        m_hat : np.ndarray = self.m[i] / (1 - self.beta1 ** self.t) # self.t is counted in Optimizer.step
        v_hat : np.ndarray = self.v[i] / (1 - self.beta2 ** self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)