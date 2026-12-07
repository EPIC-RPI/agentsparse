"""Golden model of the fixture: a count of enabled cycles and its leading zeros."""

from config import PARAMS

COUNT_W = PARAMS["COUNT_W"]


def lz_count(count: int) -> tuple[int, int]:
    """(leading zeros, empty) of a COUNT_W-bit count; zero is empty, its count all ones."""
    count %= 1 << COUNT_W
    if count == 0:
        return (1 << PARAMS["LZ_W"]) - 1, 1
    return COUNT_W - count.bit_length(), 0
