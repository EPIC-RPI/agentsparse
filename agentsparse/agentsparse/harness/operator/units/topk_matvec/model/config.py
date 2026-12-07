"""Parameters of the top-k matvec operator unit: the only place a parameter is defined.

Sizes are those of TinyLlama's ``down_proj`` (5632 activations in, 2048 outputs). ``K`` and
``DENSE`` are the defaults of the per-call configuration word (``cfg_user``): the hardware
takes both at run time, so one build serves every K and the dense baseline. Widths follow
from sizes in :func:`derive`, so a test can override ``N_IN`` or ``N_OUT`` alone
(``ASP_PARAMS='{"N_IN": 64, "N_OUT": 128}'``). The memory-path widths (``BEAT_W``,
``MAX_BURST``, ``TAG_W``, ``ADDR_W``, ...) are the harness's, in ``mp_params.svh``.
"""

PARAMS: dict[str, int] = {
    "N_IN": 5632,  # activations per frame == weight columns (a multiple of IN_ACTS)
    "N_OUT": 2048,  # outputs per frame == weight bytes per column (column >= 2 beats)
    "K": 704,  # default columns kept per frame (cfg_user); 0 or >= N_IN keeps every one
    "DENSE": 0,  # default mode (cfg_user): 1 = baseline, every column, no selector pass
    "ACT_W": 8,  # activation bits, signed
    "W_W": 8,  # weight bits, signed
    "IN_W": 256,  # input stream word bits (IN_ACTS activations per word)
    "OUT_LANE_W": 32,  # bits of one output value on the output stream (int32)
    "SEL_DEPTH": 16,  # selections buffered between the selector pass and the requests
    "COL_DEPTH": 16,  # columns in flight: requested, their beats not all accumulated
    "N_OPND": 4,  # operand-table entries of the slot (cfg_opnd_base, cfg_opnd_bytes)
    "W_OPND": 1,  # operand-table entry holding the weights (entry 0 is the stream)
    "OPND_BYTES_W": 32,  # bits of one cfg_opnd_bytes entry
    "FRAMES_W": 32,  # bits of cfg_frames
    "CFG_K_W": 16,  # cfg_user[CFG_K_W-1:0] = K
    "CFG_DENSE_BIT": 16,  # cfg_user[CFG_DENSE_BIT] = DENSE
    "MAX_MAG": 128,  # derived: 2**(ACT_W-1), the largest |x|
    "N_BINS": 129,  # derived: MAX_MAG + 1, one histogram bin per magnitude
    "MAG_W": 8,  # derived: bits of a magnitude 0..MAX_MAG
    "IDX_W": 13,  # derived: bits of a column index 0..N_IN-1
    "CNT_W": 13,  # derived: bits of a count 0..N_IN
    "ACC_W": 28,  # derived: ACT_W + W_W - 1 + bits(N_IN): exact for any frame
    "IN_ACTS": 32,  # derived: IN_W / ACT_W, activations per input word
    "IN_WORDS": 176,  # derived: N_IN / IN_ACTS, input words per frame
    "ACT_AW": 9,  # derived: activation-buffer address bits (2 slots of IN_WORDS words)
}


def _bits(n: int) -> int:
    """Bits of an index 0..n-1 (at least 1)."""
    return max(1, (n - 1).bit_length())


def derive(p: dict[str, int]) -> dict[str, int]:
    """Widths and counts that follow from the sizes."""
    max_mag = 1 << (p["ACT_W"] - 1)
    in_acts = p["IN_W"] // p["ACT_W"]
    in_words = p["N_IN"] // in_acts
    return {
        "MAX_MAG": max_mag,
        "N_BINS": max_mag + 1,
        "MAG_W": max_mag.bit_length(),
        "IDX_W": _bits(p["N_IN"]),
        "CNT_W": p["N_IN"].bit_length(),
        # |sum| <= N_IN * 2**(ACT_W+W_W-2) < 2**(ACC_W-1): no frame can overflow
        "ACC_W": p["ACT_W"] + p["W_W"] - 1 + p["N_IN"].bit_length(),
        "IN_ACTS": in_acts,
        "IN_WORDS": in_words,
        "ACT_AW": 1 + _bits(in_words),
    }


from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
