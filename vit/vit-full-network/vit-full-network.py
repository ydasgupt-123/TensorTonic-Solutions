import math
import torch

def vit_forward(image: torch.Tensor, patch_size: int, num_heads: int,
                W_patch: torch.Tensor, patch_bias: torch.Tensor,
                cls_token: torch.Tensor, pos_embed: torch.Tensor,
                encoder_weights: list, W_head: torch.Tensor) -> torch.Tensor:
    def layer_norm(values):
        mean = values.mean(dim=-1, keepdim=True)
        variance = ((values - mean) ** 2).mean(dim=-1, keepdim=True)
        return (values - mean) / torch.sqrt(variance + 1e-6)

    batch, height, width, channels = image.shape
    grid_height = height // patch_size
    grid_width = width // patch_size
    usable = image[:, :grid_height * patch_size, :grid_width * patch_size, :]
    patches = usable.reshape(batch, grid_height, patch_size, grid_width, patch_size, channels)
    patches = patches.permute(0, 1, 3, 2, 4, 5).reshape(batch, grid_height * grid_width, -1)
    tokens = patches @ W_patch + patch_bias
    tokens = torch.cat((cls_token.expand(batch, 1, -1), tokens), dim=1)
    tokens = tokens + pos_embed

    model_width = tokens.shape[-1]
    head_width = model_width // num_heads
    for weights in encoder_weights:
        normalized = layer_norm(tokens)
        q = (normalized @ weights["Wq"]).reshape(batch, -1, num_heads, head_width).transpose(1, 2)
        k = (normalized @ weights["Wk"]).reshape(batch, -1, num_heads, head_width).transpose(1, 2)
        v = (normalized @ weights["Wv"]).reshape(batch, -1, num_heads, head_width).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(head_width)
        attended = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(batch, -1, model_width)
        tokens = tokens + attended @ weights["Wo"]
        hidden = layer_norm(tokens) @ weights["W1"]
        gelu = 0.5 * hidden * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (hidden + 0.044715 * hidden ** 3)))
        tokens = tokens + gelu @ weights["W2"]

    return layer_norm(tokens[:, 0, :]) @ W_head