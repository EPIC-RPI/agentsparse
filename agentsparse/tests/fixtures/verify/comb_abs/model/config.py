"""Parameters of the equiv fixture."""

PARAMS: dict[str, int] = {
    "DATA_W": 8,  # element width, signed
    "MAG_W": 9,  # derived: DATA_W + 1
}


def derive(p: dict[str, int]) -> dict[str, int]:
    return {"MAG_W": p["DATA_W"] + 1}


from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
