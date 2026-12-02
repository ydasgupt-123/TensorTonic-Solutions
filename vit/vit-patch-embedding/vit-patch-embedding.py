import torch

def patch_embed(image: torch.Tensor, patch_size: int,
                W_proj: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Returns patch embeddings with shape (B, N, D) and the dtype of image.
    """

    batch, height, width, chanels = image.shape

    grid_height = height// patch_size

    grid_width = width// patch_size

    usable = image[:, :grid_height * patch_size, :grid_width * patch_size, :]

    patches = usable.reshape(
        batch, grid_height, patch_size, grid_width, patch_size, chanels
    )
    patches = patches.permute(0, 1, 3, 2, 4, 5)
    patches = patches.reshape(batch, grid_height * grid_width, -1)

    return patches @ W_proj + bias
    
    
    
    