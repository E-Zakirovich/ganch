"""
initializer.py
~~~~~~~~~~~~~~

with a help of this file, I can create costum weight for initialization. 
It is smth like clever way to train, with help of the method I can reach 
faster 0 loss
"""

import numpy as np

class Initializers:

    def xavier(self, n_inputs: int, n_units: int) -> np.ndarray:
        std = np.sqrt(2 / (n_inputs + n_units))
        return np.random.randn(n_inputs, n_units) * std

    def he(self, n_inputs: int, n_units: int) -> np.ndarray:
        std = np.sqrt(2 / n_inputs)
        return np.random.randn(n_inputs, n_units) * std