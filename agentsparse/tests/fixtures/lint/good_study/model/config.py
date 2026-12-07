"""Hardware parameters of the study: the only place a parameter is defined.

The flow generates hw/rtl/gen/params.svh from PARAMS; never edit that file by hand.
"""

PARAMS: dict[str, int] = {
    "DATA_W": 16,  # element width, signed two's complement
    "COUNT_W": 32,  # width of the kept-element counter
}
