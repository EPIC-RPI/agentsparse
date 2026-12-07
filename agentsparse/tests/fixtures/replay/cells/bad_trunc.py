"""Wrong twin of bad_trunc.sv (test fixture): exact product instead of the truncated one."""

import numpy as np

NAME = "bad_trunc"
W_A, W_B, W_Y = 8, 8, 16


def numerical(a, b):
    return np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)
