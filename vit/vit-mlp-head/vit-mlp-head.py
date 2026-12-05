import torch

def classification_head(encoder_output: torch.Tensor,
                        W_head: torch.Tensor) -> torch.Tensor:
    """
    Returns class logits with shape (B, C) and the dtype of encoder_output.
    """

    cls_state = encoder_output[:, 0, :]

    mean = cls_state.mean(dim = -1, keepdim = True)

    variance = ((cls_state- mean)**2).mean(dim = -1, keepdim = True)

    normalized = (cls_state - mean)/ torch.sqrt(variance + 1e-6)

    return normalized@W_head

    

    
    
