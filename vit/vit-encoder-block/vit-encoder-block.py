import torch

def vit_encoder_block(x: torch.Tensor, num_heads: int,
                      Wq: torch.Tensor, Wk: torch.Tensor, Wv: torch.Tensor,
                      Wo: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    def layer_norm(values):
        mean = values.mean(dim=-1, keepdim=True)
        variance = ((values - mean) ** 2).mean(dim=-1, keepdim=True)
        return (values - mean) / torch.sqrt(variance + 1e-6)

    batch, tokens, width = x.shape
    head_width = width // num_heads
    normalized = layer_norm(x)
    q = (normalized @ Wq).reshape(batch, tokens, num_heads, head_width).transpose(1, 2)
    k = (normalized @ Wk).reshape(batch, tokens, num_heads, head_width).transpose(1, 2)
    v = (normalized @ Wv).reshape(batch, tokens, num_heads, head_width).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / head_width ** 0.5
    weights = torch.softmax(scores, dim=-1)
    attended = (weights @ v).transpose(1, 2).reshape(batch, tokens, width)
    after_attention = x + attended @ Wo
    hidden = layer_norm(after_attention) @ W1
    gelu = 0.5 * hidden * (1.0 + torch.tanh((2.0 / torch.pi) ** 0.5 * (hidden + 0.044715 * hidden ** 3)))
    return after_attention + gelu @ W2