import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    trained_weights  = [weight.clone() for weight in weights]
    trained_biases = [bias.clone() for bias in biases]

    current = inputs
    outputs = []

    for weight, bias in zip(trained_weights, trained_biases):

        current = current@weight.transpose(0,1) + bias

        current = torch.tanh(current)
        outputs.append(current)

    return (current, outputs)
        
