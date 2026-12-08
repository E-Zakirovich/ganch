"""
optimizer.py
~~~~~~~~~~~~

Base class for every optimizer. step() takes the model's params and grads
(same order, from model.params() and model.grads()) and updates every
parameter IN PLACE, so the layers see the new weights. Each optimizer only
writes its own update() rule.
"""

import numpy as np

class Optimizer:

    def __init__(self, lr : float):
        self.lr : float = lr # learning rate: how big each update step is
        self.t : int = 0     # number of steps done so far (Adam needs it)

    def step(self, params : list, grads : list) -> None:
        self.t += 1
        for i, (param, grad) in enumerate(zip(params, grads)):
            self.update(i, param, grad) # i = position of the parameter, used to keep its own state

    def update(self, i : int, param : np.ndarray, grad : np.ndarray) -> None:
        raise NotImplementedError # each optimizer writes its own update rule