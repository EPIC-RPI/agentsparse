"""Parameters of the attention unit at the decode kernel's boundary (study dk-attn): the only
place a parameter is defined. Brought in from an earlier attention study of this project at 501ad12
(PROVENANCE.md); the one change there: the base point is D = 64, the kernel's head width
(decode-kernel contract section 4, HEAD_DIM), so every run, export and synthesis of this
study is D = 64 without --set. The rest of the original docstring follows.

The unit's own parameters (contract.md section 4 of the attention study).

Phase 1 holds the arithmetic the golden model and the accuracy experiment share (head
width, page size, the tier allocation, the reconstruction and the exponent). The port
widths of the operator slot (256-bit beats, 64-bit addresses, 2-bit tags) are the harness's
(``hw/rtl/gen/op_params.svh``, ``mp_params.svh``). Phase 2 adds the engine's parameters
(after BURST_BYTES); ``PER_CALL`` names those a call carries at run time. The base point is the contract's: D = 128 (Llama-3.2-3B),
pages of 16 tokens, three queries per frame; D = 64 is the second design point of the
engine (Llama-3.2-1B; contract section 4, amendment 2026-11-24). TIER_* are counts of pages per precision;
P1_REPR 0 two's complement, 1 sign-magnitude; PAD_PCT the adjustment value as a percentage
of the dropped range; FORM 0 two-pass, 1 online, 2 fixed reference.
"""

PARAMS: dict[str, int] = {
    "D": 64,  # channels per head (the kernel's HEAD_DIM; 128 in the attention study)
    "T": 16,  # tokens per page
    "G_Q": 3,  # queries per frame (the query heads of one KV head)
    "TIER_8": 8,  # pages read at 8 bits (ranks 0 .. TIER_8 - 1)
    "TIER_6": 0,
    "TIER_4": 16,
    "TIER_2": 0,
    "P1_REPR": 1,  # phase 1: 0 two's complement, 1 sign-magnitude (Q2: sign-magnitude chosen);
    # renamed from REPR (2026-11-23): a capture's REPR is the per-frame flag, not this
    "PAD_PCT": 50,  # adjustment value, percent of the dropped range (floor)
    "ZF": 0,  # zero filter
    "FORM": 0,  # 0 two-pass, 1 online, 2 fixed reference
    "EXP_W": 16,  # table entries are EXP_W + 1 bits
    "EXP_F": 6,  # table index bits (2**EXP_F entries)
    "FY": 8,  # fractional bits of the base-2 logit
    "N_PAGE_MAX": 128,  # resident pages per KV head
    "SLICE_BYTES": 1024,  # derived: T * D / 2, one 2-bit slice of a page (the granule G)
    "PAGE_STRIDE": 4128,  # derived: 2 T + 4 SLICE_BYTES
    "BURST_BYTES": 512,  # the port's longest request: 16 beats of 32 bytes
    # ---- phase 2 (2026-11-23): the RTL engine op_spa (contract.md section 4, phase 2) ----
    "G_MAX": 4,  # queries per frame at most (Llama-3.1-8B-Instruct: 4)
    "G": 4,  # per call: queries per frame of the call (stream and output row sizes)
    "LANES": 32,  # key channels dequantized and multiplied per cycle
    "VLANES": 32,  # value channels weighted and accumulated per cycle
    "N_CAND_MAX": 4096,  # candidates of a ranked frame at most (score RAM depth)
    "SCORE_W": 24,  # bits of a centroid score (G_MAX * 127 * 127 * D fits; also at D = 64,
    # where 23 would do, but SCORE_W / RADIX_W must be whole passes)
    "RADIX_W": 8,  # bits of one radix digit of the selection (SCORE_W / RADIX_W passes:
    # 3 of 256 bins, two of them streaming the scores; 6 gave 4 passes of 64 bins. The
    # library's asp_kth_scan_props bounds a 256-bin walk since its age counter was widened)
    "Y_W": 48,  # bits of a base-2 logit y
    "KF_MIN": -2,  # smallest kf of the unit's domain (left shift 8 - KF_MIN at most)
    "ACC_W": 64,  # bits of acc and den (the output words)
    "MAX_OUT": 16,  # resident requests outstanding at most
    "SEG_DEPTH": 32,  # segment descriptors queued between the scheduler and the router
    "VBUF": 32,  # value-side beats buffered after the router (0: none; the second revision:
    # the response stream no longer waits for the value side, the key side of the next page
    # runs while the value side works; a power of two)
    "PAGE_FIFO": 8,  # selected pages queued between the rank and the scheduler
    # ---- the two-frame revision (2026-11-24): two frames in flight (contract amendment) ----
    "FLIGHT": 2,  # frames in flight: 1 one at a time (the old order), 2 the next frame's
    # load, centroids and selection while this frame fetches and accumulates
    "CENT_CHUNK": 0,  # candidates per centroid fetch, a power of two (0: one fetch per
    # frame, the trace's; the sweep of 2026-11-24 found no gain from chunks, the study's design log)
    "CENT_EVERY": 0,  # back-frame fetches between two centroid chunks when both wait
    # (0: the centroid chunks first)
    "OUT_Q_BYTES": 1056,  # derived: one query's output words, 8 (D + 1) to a whole beat
    "DENSE": 0,  # per call: cfg_user bit 0, every frame of the call in the dense mode
    # ---- dk-attn (2026-11-27): the adapter at the kernel's boundary ----
    "AK_G_BYTE": 33,  # the descriptor byte holding g (spa_frame.DESC_FIELDS; in beat 1)
    "AK_DEPTH": 4,  # frames whose output is owed, queued between ak_gtap and ak_fill
    "AK_FILL": 1,  # 1: ak_fill writes the filler frame; 0 only for the negative control
    # nc-no-fill (study.toml)
    "NC_TAIL_SM": 0,  # benches only: 1 builds the tails as the kernel contract writes them
    # (values sign-magnitude, dk_kv.pack_tail): the negative control nc-signmag-tail
    "N6_CTX": 0,  # benches only: 0 the regression's tests; a context length (4096, 16384)
    # runs only tb/attn_k's n6_cycles at it (kernel question N6, asp harness sim --level unit)
    "N6_ALLOC": 0,  # benches only, with N6_CTX: the tier table, 0 u4lv, 1 t84lv16, 2 u8
}
PER_CALL: tuple[str, ...] = ("G", "DENSE")


def derive(p: dict[str, int]) -> dict[str, int]:
    """Values computed from others (applied after overrides, unless set explicitly)."""
    g = p["T"] * p["D"] // 2
    return {"SLICE_BYTES": g, "PAGE_STRIDE": 2 * p["T"] + 4 * g,
            "OUT_Q_BYTES": -(-8 * (p["D"] + 1) // 32) * 32}


from agentsparse.flow.params import finalize

finalize(globals())
