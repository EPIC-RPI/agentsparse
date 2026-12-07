"""Parameters of sat-add: the only place a parameter is defined (contract section 4).

Override for one run with `asp regress --set SATURATE=0`; the two lines at the bottom
apply such overrides when a golden test or testbench imports this file.
"""

PARAMS: dict[str, int] = {
    "DATA_W": 8,  # element width, signed two's complement
    "SATURATE": 1,  # 1: clamp to the signed range; 0: wrap around (the baseline)
    "SUM_W": 9,  # derived: DATA_W + 1, the exact sum of two DATA_W-bit numbers
    "TB_N": 256,  # stream length a testbench drives
}


def derive(p: dict[str, int]) -> dict[str, int]:
    """Values computed from others (applied after overrides, unless set explicitly)."""
    return {"SUM_W": p["DATA_W"] + 1}


from agentsparse.flow.params import finalize

finalize(globals())
