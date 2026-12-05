"""
layers.py
~~~~~~~~~

with a help of this file, i will store each neurons, their activation functions. 
This file is core of the whole project.
"""

import numpy as np
from activations import Activations
from initializers import Initializers

class Layer:

    def __init__(self, number_of_inputs : np.int_, number_of_outputs : np.int_, function : np.str_):
        self.number_of_inputs : np.int_ = number_of_inputs # number of intputs for the each neuron
        self.number_of_outputs : np.int_ = number_of_outputs # number of outputs for each neuron
        activations = Activations() # call activation functions from activation functions stored file
        self.function = self.function # key word for importing activation fucntions
        self.activation_function = getattr(activations, self.function) # calling the activation function here
        self.activation_function_derivative = getattr(activations, f"{self.function}_grad") # calling the activation functions grad methods
        self.weights= Initializers().He(number_of_inputs, number_of_outputs) if self.function == "relu" else Initializers().Xavier(number_of_inputs, number_of_outputs) # initialize weights based on the type of activation functions and number of inputs and outputs
        self.bias = np.zeros(number_of_outputs) # initialize biases as 0

    def forward(self, Z : np.ndarray) -> np.ndarray:
        ...

    def backward(self, Z : np.ndarray) -> np.ndarray:
        ...