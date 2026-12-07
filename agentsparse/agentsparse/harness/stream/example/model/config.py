"""Parameters of the stream example: the widths the card kernel is built with.

IN_W = 256 is one HBM read beat per unit word, so the unit is fed at the full port rate
and the card measures whether the chain sustains one beat per cycle; OUT_W = 512 lets the
run-length unit carry a 256-bit count (it needs OUT_W > IN_W) and makes an expanding output
consumer-bound (two read beats per output word), which the card then shows.
"""

PARAMS = {
    "IN_W": 256,  # stream input word bits (= one read beat)
    "OUT_W": 512,  # stream output word bits
}

from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
