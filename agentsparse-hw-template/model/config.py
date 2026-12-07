"""Parameters of the worked example: the only place a parameter is defined.

PARAMS holds every value the hardware, the golden model and the testbenches use; nothing
else may write a literal width or size (contract hardware-style.md, rule S8). derive()
computes the values that follow from others, so a one-run override of DATA_W also moves
MAG_W and THRESH_W. The package renders PARAMS into hw/rtl/gen/params.svh and
hw/hls/gen/params.h (committed, never edited) and checks them on every `asp regress`.

Override for one run without editing this file: `asp regress --set DATA_W=12`, or
ASP_PARAMS='{"DATA_W": 12}'. The two lines at the bottom apply those overrides, so a
golden model or testbench that reads config.PARAMS always sees the point being run.
"""

PARAMS: dict[str, int] = {
    "DATA_W": 16,  # element width, signed two's complement
    "COUNT_W": 32,  # width of the kept-element counter; it wraps
    "TB_N_MAX": 256,  # longest stream a testbench drives; the HLS m_axi depth
    "MAG_W": 17,  # derived: DATA_W + 1, so the magnitude of the most negative value fits
    "THRESH_W": 15,  # derived: DATA_W - 1, a threshold is a non-negative DATA_W magnitude
}


def derive(p: dict[str, int]) -> dict[str, int]:
    """Values computed from others (applied after overrides, unless set explicitly)."""
    return {"MAG_W": p["DATA_W"] + 1, "THRESH_W": p["DATA_W"] - 1}


from agentsparse.flow.params import finalize

finalize(globals())
