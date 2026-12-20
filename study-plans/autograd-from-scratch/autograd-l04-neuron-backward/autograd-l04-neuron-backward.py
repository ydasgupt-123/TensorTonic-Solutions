import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """

    pre = torch.sum(inputs * weights) + bias

    output = torch.tanh(pre)

    local_gradient = upstream_gradient*(1-(output*output))

    input_gradients = local_gradient * weights

    weight_gradients = local_gradient * inputs

    bias_gradient = local_gradient

    return (output, input_gradients, weight_gradients, bias_gradient)
    
