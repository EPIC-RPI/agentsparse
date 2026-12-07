"""Parameters of the vendored-cell fixture."""

PARAMS: dict[str, int] = {
    "COUNT_W": 16,  # counter bits
    "LZ_W": 4,  # bits of a leading-zero count of a COUNT_W-bit value
}

from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
