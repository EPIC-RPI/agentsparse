"""Parameters of the element tasks: the only place a parameter is defined.

The package renders PARAMS into hw/hls/gen/params.h (committed, never edited) and checks
it on every `asp regress`; a one-run override goes through `--set NAME=V` or ASP_PARAMS.
Names follow the kernel contract (decode-kernel/contract.md section 4) where it has
one. The two lines at the bottom apply the overrides, so the golden model and the vector
writer always see the point being run.
"""

PARAMS: dict[str, int] = {
    "W_E": 16,  # f32 lanes in a vector word (kernel contract 4: 4, 8, 16); word = 32 W_E + last
    "D_MAX": 2048,  # longest vector d_norm and d_state hold (D_MODEL at l1b)
    "N_MAX": 8192,  # longest vector d_quant holds (D_FF at l1b)
    "HEAD_DIM": 64,  # rope head width (toy-D and l1b; toy-B is 16)
    "G_Q": 4,  # query heads per KV head (toy-D and l1b; toy-B is 2)
    "RMS_EPS_BITS": 0x3727C5AC,  # f32(RMS_EPS = 1e-5) as binary32 bits (kernel contract P4)
    "FMUL_OWN": 1,  # 1: float multiply by the integer own function; 0: the Vitis operator
    "FADD_OWN": 1,  # 1: float add and subtract by the integer own function; 0: the operator
    "TB_BENCH": 0,  # vectors only: 1 writes one command of the l1b length (cycles a vector)
    "DEFECT": 0,  # planted negative control: 0 none, 1 d_norm order, 2 d_quant rounding,
    #               3 d_swiglu table index, 4 d_rope pair order, 5 d_had stage order reversed,
    #               6 d_hadq's code rounding floors, 7 d_hadq's streaming
    #               stages wrap at 31 bits (the study's design log)
    "HAD_NMAX": 8192,  # longest vector d_had transforms (D_FF at l1b; toy-D 1,024, toy-B 128)
    # Lane sharing (the study's design log, "lane sharing in the slow-fed tasks"): how many stream
    # words' worth of lanes share one operator group in a loop whose input arrives far
    # slower than a word a cycle. The same operations in the same order at every setting.
    "SWIGLU_SHARE": 8,  # d_swiglu: 1, 2, 4, 8 (8: one sigmoid and two multipliers)
    "ROPE_SHARE": 8,  # d_rope: 1, 2, 4, 8, 16 (8: two lanes a cycle)
    "STATE_SHARE": 8,  # d_state ADD: 1, 2, 4, 8, 16 (8: two adders)
    "NORM_SHARE": 8,  # d_norm pass 1: 1 (16 lanes, a trip in 6 cycles), 8 (2 lanes a cycle), 16
    "HAD_SHARE": 2,  # d_had: words' worth of lanes that share an adder (1, 2, 4, 8, 16): the
    #                  transform moves W_E / HAD_SHARE lanes a cycle through 13 stages; the same
    #                  bits at every setting (the study's design log, the table)
    "HAD_LOG_C": 3,  # derived: log2 (W_E / HAD_SHARE), the butterfly stages inside a chunk
    "HAD_LOG_N": 13,  # derived: log2 HAD_NMAX
    # d_hadq / d_hadqf: d_had in fixed point, fused with the down-projection quantiser
    # (the study's design log, "d_hadq"). The same framing as d_had; integer butterflies.
    "HQ_W": 24,  # bits of the two's-complement input after conversion: 16, 20, 24, 32
    "HQ_MODE": 0,  # 0 static: the scale 2^F, F = int8 arg0 of the command; 1 block: one
    #                exponent a frame (its largest), which buffers the frame first
    "HQ_SHARE": 2,  # words' worth of lanes that share an adder (1, 2, 4), as HAD_SHARE
    "HQ_SHIFT": 0,  # bit s set: stage s (step 2^s) floors its outputs by one bit (>> 1);
    #                 0 is full growth (exact: no rounding inside the transform)
    "HQ_MQ": 8,  # fraction bits of the quantiser's reciprocal M (M < 2^(HQ_MQ + 9))
    "HQ_LOG_C": 3,  # derived: log2 (W_E / HQ_SHARE), the butterfly stages inside a chunk
}


def derive(p: dict[str, int]) -> dict[str, int]:
    """Values computed from others: d_had's word width and longest vector as powers of
    two."""
    return {"HAD_LOG_C": (p["W_E"] // p["HAD_SHARE"]).bit_length() - 1,
            "HAD_LOG_N": p["HAD_NMAX"].bit_length() - 1,
            "HQ_LOG_C": (p["W_E"] // p["HQ_SHARE"]).bit_length() - 1}


from agentsparse.flow.params import finalize

finalize(globals())
