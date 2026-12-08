"""
model.py
~~~~~~~~

Model holds a list of layers and moves data through them. Forward goes
through the layers in order, backward goes through them in reverse.
params() and grads() hand the weights and their gradients to the optimizer.
The model itself does no math, every calculation happens inside the layers.
"""

import numpy as np
from .layers import Layer

class Model:

    def __init__(self, layers : list):
        if len(layers) == 0: # a model needs at least one layer
            raise ValueError("Model needs at least one layer")
        for i in range(1, len(layers)): # sizes must connect: outputs of one layer = inputs of the next
            if layers[i].number_of_inputs != layers[i - 1].number_of_outputs:
                raise ValueError(
                    f"Layer {i + 1} expects {layers[i].number_of_inputs} inputs, "
                    f"but layer {i} gives {layers[i - 1].number_of_outputs} outputs"
                )
        for i, layer in enumerate(layers[:-1]): # softmax only makes sense on the output layer
            if layer.function == "softmax":
                raise ValueError(f"Softmax can only be used on the last layer, but layer {i + 1} uses it")
        self.layers : list = layers

    # forward: X goes through every layer in order, the last output is y_pred
    def forward(self, X : np.ndarray) -> np.ndarray:
        A : np.ndarray = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    # backward: the gradient from the loss goes through the layers in reverse.
    # The last layer gets is_output=True, because the loss already gives dZ.
    def backward(self, grad : np.ndarray) -> np.ndarray:
        last : int = len(self.layers) - 1
        for i in range(last, -1, -1):
            grad = self.layers[i].backward(grad, is_output=(i == last))
        return grad

    # the real arrays (not copies), so the optimizer can update them in place
    def params(self) -> list:
        result : list = []
        for layer in self.layers:
            result.append(layer.weights)
            result.append(layer.bias)
        return result

    # same order as params(): [dW1, db1, dW2, db2, ...]
    def grads(self) -> list:
        result : list = []
        for layer in self.layers:
            result.append(layer.dW)
            result.append(layer.db)
        return result