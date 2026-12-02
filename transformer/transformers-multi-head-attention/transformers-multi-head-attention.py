import torch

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
    
    
