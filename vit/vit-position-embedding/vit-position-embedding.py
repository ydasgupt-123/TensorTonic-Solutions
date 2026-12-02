import torch

def add_position_embedding(patches: torch.Tensor,
                           pos_embed: torch.Tensor) -> torch.Tensor:
    """
    Returns the tokens after adding position embeddings, with the shape and dtype of patches.
    """
    return patches + pos_embed