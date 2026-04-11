from collections.abc import Sequence
from dataclasses import dataclass
import sys
import numpy as np
from numpy.typing import NDArray

mlp_shape = (2, 3, 1)

class ActivationFunction:
    def __call__(self, input: NDArray) -> NDArray:
        raise NotImplementedError()

class Tenh(ActivationFunction):
    def __call__(self, input: NDArray) -> NDArray:
        return np.tanh(input)

@dataclass
class Layer():
    weights: NDArray
    biases: NDArray
    activation_function: ActivationFunction
    
    def __call__(self, input: NDArray) -> NDArray:
        return self.activation_function(input @ self.weights.T  + self.biases)
def calc_array_shape(mlp_shape: Sequence[int])-> list[tuple[int, int]]:
    res = []
    for col, rows in zip(mlp_shape, mlp_shape[1:]):
        res.append((col, rows))
    return res


def create_layers(arr_shape : Sequence[Sequence[int]]) -> list[Layer]:
    '''Creates a layers with weights and biasas out of the shape
    '''
    res = []
    for row, column in arr_shape:
        weights = np.random.rand(column, row) 
        bias = np.random.rand(1, column)
        res.append(Layer(weights, bias, Tenh()))
    return res

class Network():
    def __init__(self, mlp_shape : tuple[int]):
        self.layers: list[Layer] = create_layers(calc_array_shape(mlp_shape))

    def __call__(self, input : Sequence[float]) -> NDArray:
        fst_layer = self.layers[0]
        output = fst_layer(input)
        for layer in self.layers[1:]:
            output = layer(output)
        return output

def main(args: Sequence[str] | None = None) -> int:
    network = Network((2,3,1))
    print(network((2,1)))
    #print(Layer.calc_array_shape((2,3,1)))
    #print(network.create_layers(array_shape))
    #array_shape = calc_array_shape((2,3,1))
    #print(network.create_layers(array_shape)) 
    return 0


if __name__ == "__main__":
    exit(main(sys.argv[1:]))
