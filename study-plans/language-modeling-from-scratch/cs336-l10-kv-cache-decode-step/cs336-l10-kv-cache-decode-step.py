import math
import torch

def kv_cache_decode_step(query, new_key, new_value, key_cache, value_cache,
                         num_query_heads, num_kv_heads):
    """
    Returns: dictionary containing output and updated caches
    """
    updated_keys = torch.cat((key_cache, new_key.unsqueeze(2)), dim=2)
    updated_values = torch.cat((value_cache, new_value.unsqueeze(2)), dim=2)
    group_size = num_query_heads // num_kv_heads
    scale = math.sqrt(query.shape[-1])
    output = torch.zeros(query.shape, dtype=torch.float32, device=query.device)
    for batch in range(query.shape[0]):
        for kv_head in range(num_kv_heads):
            keys = updated_keys[batch, kv_head].float()
            values = updated_values[batch, kv_head].float()
            for member in range(group_size):
                query_head = kv_head * group_size + member
                scores = keys @ query[batch, query_head].float() / scale
                weights = torch.softmax(scores, dim=0)
                output[batch, query_head] = weights @ values
    return {
        "output": output.to(query.dtype),
        "new_key_cache": updated_keys,
        "new_value_cache": updated_values,
    }