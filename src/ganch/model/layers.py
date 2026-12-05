"""
layers.py
~~~~~~~~~

with a help of this file, i will store each neurons, their activation functions. 
This file is core of the whole project.
"""

import numpy as np

class Layer:

    def __init__(self):
        ...

    def forward(self, Z : np.ndarray) -> np.ndarray:
        ...

    def backward(self, Z : np.ndarray) -> np.ndarray:
        ...