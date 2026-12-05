"""
activations.py
~~~~~~~~~~~~~~

Inside  of this file I am going to write ReLU, Sigmoid, Softmax
activation functions and their gradient methods for each. Also,
I will use OOP for whole file and NumPy package. 
"""

import numpy as np

class Activations:

    def __init__(self):
        pass

    def sigmoid(self, Z : np.ndarray) -> np.ndarray:
        ...

    def sigmoid_grad(self, A : np.ndarray) -> np.ndarray:
        ...

    def relu(self, Z : np.ndarray) -> np.ndarray:
        ...

    def relu_grad(self, A : np.ndarray) -> np.ndarray:
        ...

    def softmax(self, Z : np.ndarray) -> np.ndarray:
        ...

    def softmax_grad(self, A : np.ndarray) -> np.ndarray:
        ...