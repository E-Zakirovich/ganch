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
    and grdient or df(Z) / dZ = f(Z) x (1 - f(Z)). Basically, sigmoid is used in 
    output layers for classification projects
    """
    def sigmoid(self, Z : np.ndarray) -> np.ndarray:
        Z : np.ndarray = np.clip(Z, -500, 500)  # avoid bigger range
        result : np.ndarray = 1 / (1 + np.exp(-Z))
        return result

    def sigmoid_grad(self, A : np.ndarray) -> np.ndarray:
        gradient : np.ndarray = A * (1 - A)
        return gradient

    """
    ReLU activation function. Mathematical formula for ReLU is f(Z) = Max(Z). 
    and gradient for ReLU is f'(Z) = 1 if f(Z) > 0 else 0. Basically, ReLU
    activation function is used inside of hidden layers for any kind of pro-
    jects.
    """
    def relu(self, Z : np.ndarray) -> np.ndarray:
        result : np.ndarray = np.maximum(0, Z)
        return result

    def relu_grad(self, A : np.ndarray) -> np.ndarray:
        gradient : np.ndarray = (A > 0).astype(float)
        return gradient

    """
    Softmax activation functions. mathematical formula for Softmax
    """
    def softmax(self, Z : np.ndarray) -> np.ndarray:
        exp_Z : np.ndarray = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        result : np.ndarray = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        return result

    def softmax_grad(self, A : np.ndarray, dA: np.ndarray) -> np.ndarray:
        sum_term : np.ndarray = np.sum(dA * A, axis=1, keepdims=True)
        gradient : np.ndarray = A * (dA - sum_term)
        return gradient

    """
    Linear activation function is used is regression problem
    """
    def linear(self, Z: np.ndarray) -> np.ndarray:
        return Z

    def linear_grad(self, A: np.ndarray) -> np.ndarray:
        return np.ones_like(A)