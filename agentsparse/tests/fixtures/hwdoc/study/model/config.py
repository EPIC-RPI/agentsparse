"""Parameters of the hwdoc fixture."""

PARAMS: dict[str, int] = {
    "LANES": 3,  # lanes instantiated by the generate loop
    "W": 6,  # lane data width
    "DEPTH": 4,  # FIFO entries
}


from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
