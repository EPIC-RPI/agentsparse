"""Twin of the wide_mul fixture: the exact product with its 4 low bits cleared."""

import numpy as np

NAME = "wide_mul"
W_A, W_B, W_Y = 12, 12, 24


def numerical(a, b):
    return (np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)) & ~0xF
