import torch

def bert_embeddings(token_ids: torch.Tensor, segment_ids: torch.Tensor,
                    token_embeddings: torch.Tensor, position_embeddings: torch.Tensor,
                    segment_embeddings: torch.Tensor) -> torch.Tensor:
    """
    Returns the BERT input embeddings with shape (B, S, H) and the dtype of token_embeddings.
    """
    sequence_length = token_ids.shape[1]
    token_values = token_embeddings[token_ids]
    position_values = position_embeddings[:sequence_length]
    segment_values = segment_embeddings[segment_ids]
    return token_values + position_values + segment_values