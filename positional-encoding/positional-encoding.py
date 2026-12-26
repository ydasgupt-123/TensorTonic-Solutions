import numpy as np
import math

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    table = []

    for pos in range(seq_len):
        row = []

        for column in range(d_model):

            pair = column//2

            angle = pos/base**(2*pair/d_model)

            if column %2 ==0:
                row.append(math.sin(angle))

            else:
                row.append(math.cos(angle))

        table.append(row)
    return np.array(table)

    

    
    