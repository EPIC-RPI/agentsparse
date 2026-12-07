"""Golden model of the hwdoc fixture."""


def lane(x: int, w: int) -> int:
    """One lane: the running sum of its inputs, modulo 2**w."""
    return x % (1 << w)


def top(xs: list[int], w: int) -> list[int]:
    return [lane(x, w) for x in xs]
