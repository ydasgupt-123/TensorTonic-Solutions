import torch

def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    mean = x.mean(dim = -1, keepdim = True)

    var = x.var(dim = -1, keepdim = True, correction = 0)

    normalized = (x-mean)/torch.sqrt(var + eps)

    return gamma * normalized + beta
    

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    batch, _, d_model = Q.shape

    d_k = d_model//num_heads

    def split_heads(projected):
        return projected.reshape(batch, -1, num_heads, d_k).transpose(1,2)

    q = split_heads(Q@W_q)
    k = split_heads(K@W_k)
    v = split_heads(V@W_v)

    scores = q@k.transpose(-2,-1)/d_k**0.5

    weights=torch.softmax(scores, dim = -1)

    heads = weights @v

    merged = heads.transpose(1,2).reshape(batch, -1, d_model)

    return merged@W_o

def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    """
    hidden = torch.relu(x@W1 + b1)

    return (hidden@W2 + b2)

def encoder_block(x: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                  W_o: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                  W2: torch.Tensor, b2: torch.Tensor, gamma1: torch.Tensor,
                  beta1: torch.Tensor, gamma2: torch.Tensor, beta2: torch.Tensor,
                  num_heads: int) -> torch.Tensor:
    """
    Returns the post-normalized Transformer encoder states with the shape and dtype of x.
    """
    attended = multi_head_attention(x,x,x,W_q, W_k, W_v, W_o, num_heads)

    z = layer_norm(x + attended, gamma1, beta1)

    transformed = feed_forward(z, W1, b1, W2, b2)

    return layer_norm(z + transformed, gamma2, beta2)