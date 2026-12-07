"""Parameters of the gls fixture."""

PARAMS: dict[str, int] = {
    "DATA_W": 8,  # operand width
}

from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
