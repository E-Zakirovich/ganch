"""
layers.py
~~~~~~~~~

with a help of this file, i will store each neurons, their activation functions. 
This file is core of the whole project.
"""

import numpy as np
from .activations import Activations
from .initializers import Initializers

class Layer:

    def __init__(self, number_of_inputs : np.int_, number_of_outputs : np.int_, function : np.str_):
        self.number_of_inputs : np.int_ = number_of_inputs # number of intputs for the each neuron
        self.number_of_outputs : np.int_ = number_of_outputs # number of outputs for each neuron
        activations = Activations() # call activation functions from activation functions stored file
        self.function = function # key word for importing activation fucntions
        valid_functions = ["relu", "sigmoid", "softmax", "linear"] # all supported activation functions
        if function not in valid_functions: # stop early with a clear message instead of a confusing AttributeError
            raise ValueError(f"Unknown activation '{function}'. Choose from: {', '.join(valid_functions)}")
        self.activation_function = getattr(activations, self.function) # calling the activation function here
        self.activation_function_derivative = getattr(activations, f"{self.function}_grad") # calling the activation functions grad methods
        self.weights= Initializers().he(number_of_inputs, number_of_outputs) if self.function == "relu" else Initializers().xavier(number_of_inputs, number_of_outputs) # initialize weights based on the type of activation functions and number of inputs and outputs
        self.bias = np.zeros((1, number_of_outputs)) # initialize biases as 0 

    # with a help of forward prop, i can reach untill output layer, the I can calculate the loss. And then, I can interact with backward
    def forward(self, X : np.ndarray) -> np.ndarray:
        self.X = X
        Z : np.ndarray = self.X @ self.weights + self.bias
        result : np.ndarray = self.activation_function(Z)
        self.A = result
        return result

    def backward(self, grad: np.ndarray, is_output: bool = False) -> np.ndarray:
        B = self.X.shape[0]
        if is_output:
            dZ = grad # output layer + matching loss: the loss already gives dZ
        elif self.function == "softmax":
            dZ = self.activation_function_derivative(self.A, grad)
        else:
            dZ = grad * self.activation_function_derivative(self.A) 
        self.dW = self.X.T @ dZ / B
        self.db = dZ.sum(axis=0, keepdims=True) / B
        return dZ @ self.weights.T