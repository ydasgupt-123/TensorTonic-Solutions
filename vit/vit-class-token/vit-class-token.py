import torch

def prepend_class_token(patches: torch.Tensor,
                        cls_token: torch.Tensor) -> torch.Tensor:
    tokens = cls_token.expand(patches.shape[0], 1, patches.shape[-1])
    return torch.cat((tokens, patches), dim=1)
