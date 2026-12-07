"""Twin of the drift fixture, with a NAME that disagrees too."""

import numpy as np

NAME = "drift_cell_old"


def numerical(a, b):
    return np.asarray(a, dtype=np.int64) + np.asarray(b, dtype=np.int64)
