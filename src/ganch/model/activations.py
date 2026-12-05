"""
activations.py
~~~~~~~~~~~~~~

Inside  of this file I am going to write ReLU, Sigmoid, Softmax
activation functions and their gradient methods for each. Also,
I will use OOP for whole file and NumPy package. 
"""

import numpy as np

class Activations:

    """
    Sigmoid activation function. Mathematical formula is f(Z) = 1 / (1 + e ^ (-Z))
    and grdient or df(Z) / dZ = f(Z) x (1 - f(Z)). 
    """
    def sigmoid(self, Z : np.ndarray) -> np.ndarray:
        result : np.ndarray = 1 / (1 + np.exp(-Z))
        return result

    def sigmoid_grad(self, A : np.ndarray) -> np.ndarray:
        gradient : np.ndarray = A * (1 - A)
        return gradient

    def relu(self, Z : np.ndarray) -> np.ndarray:
        ...

    def relu_grad(self, A : np.ndarray) -> np.ndarray:
        ...

    def softmax(self, Z : np.ndarray) -> np.ndarray:
        ...

    def softmax_grad(self, A : np.ndarray) -> np.ndarray:
        ...