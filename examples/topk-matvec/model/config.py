"""Parameters of topk-matvec: the only place a parameter is defined.

K and N_IN are shared with the policy and come from `spec.json` (K = 704, N_IN = 5632);
the values below are the fallbacks without it. Widths follow from sizes in derive(), so a
sweep can override K or N_IN alone (`asp sweep --grid K=704,1056,1408`).
"""

PARAMS: dict[str, int] = {
    "N_IN": 5632,  # activations per vector == weight columns
    "N_OUT": 16,  # output rows computed in parallel (elements per weight column word)
    "K": 704,  # columns read per vector (top-k by |x|)
    "ACT_W": 8,  # activation width, signed
    "W_W": 8,  # weight width, signed
    "DENSE": 0,  # 1: baseline, selector replaced by an index counter (needs K == N_IN)
    "COUNT_W": 32,  # width of the cols_read counter
    "MAX_MAG": 128,  # derived: 2**(ACT_W-1), the largest |x| (of -2**(ACT_W-1))
    "N_BINS": 129,  # derived: MAX_MAG + 1, one histogram bin per magnitude 0..MAX_MAG
    "MAG_W": 8,  # derived: bits of a magnitude 0..MAX_MAG
    "IDX_W": 13,  # derived: bits of a column index 0..N_IN-1
    "CNT_W": 13,  # derived: bits of a count 0..N_IN (histogram bins, kept counts)
    "ACC_W": 26,  # derived: ACT_W + W_W + bits(K), accumulator width, signed
}


def derive(p: dict[str, int]) -> dict[str, int]:
    """Widths that follow from the sizes."""
    max_mag = 1 << (p["ACT_W"] - 1)
    return {
        "MAX_MAG": max_mag,
        "N_BINS": max_mag + 1,
        "MAG_W": max_mag.bit_length(),
        "IDX_W": (p["N_IN"] - 1).bit_length(),
        "CNT_W": p["N_IN"].bit_length(),
        "ACC_W": p["ACT_W"] + p["W_W"] + p["K"].bit_length(),
    }


from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
