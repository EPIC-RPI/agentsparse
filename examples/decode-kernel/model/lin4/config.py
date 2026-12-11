"""Parameters of the lin4 lane group: the only place a parameter is defined.

The base point is one lane group of the decode kernel at `l1b` (decode-kernel
contract.md section 4; this study's contract section 4). derive() computes the values
that follow from others, so `--set ACC_W=42` or `--set D_IN_MAX=1024` moves everything
that depends on them. The package renders PARAMS into hw/rtl/gen/params.svh (committed,
never edited) and checks it on every `asp regress`.
"""

import math

PARAMS: dict[str, int] = {
    # stream harness widths (contract 2.2)
    "IN_W": 256,  # harness input word: one activation word or one weight beat
    "OUT_W": 128,  # harness output word: one row word (contract 3.2)
    "CFG_W": 48,  # cfg_user: {rows_en, rows, layer, nports, port} (contract 2.2)
    # the kernel's formats (decode-kernel contract.md 3.1 to 3.3)
    "BEAT_W": 256,  # weight beat and activation word bits
    "GROUP": 32,  # columns one group mantissa covers
    "M_W": 16,  # group mantissa and m_row bits (unsigned)
    "E_W": 8,  # row exponent bits (carried in the row word, not used)
    "XD_W": 9,  # lane operand code - z, signed, in [-255, 255]
    "WQ_W": 5,  # lane weight operand: a nibble sign- or zero-extended
    "PROD_W": 13,  # lane product, at most 15 * 255 = 3,825 in magnitude
    "ACC_W": 48,  # row accumulator (43 bits needed at the head bound)
    # this lane group
    "D_IN_MAX": 8192,  # longest activation vector the RAM holds (D_FF at l1b)
    "PORT_W": 8,  # bits of cfg_port and cfg_nports
    "SITE_W": 8,  # bits of the activation site and matrix ids the group compares
    "LAYER_W": 8,  # bits of the header's layer field and of cfg_layer
    "ROWS_W": 16,  # bits of cfg_rows: rows a run carries on this port (U4)
    "DIN_W": 16,  # bits of the proposed header field d_in (U10)
    "LANE_PIPE": 2,  # asp_mac_lanes PIPE: registered stages before its add
    "ROWQ": 8,  # rows in flight and the depth of the row FIFOs (a power of two)
    "TREE_R": 2,  # adder levels between registers in the group sums
    "ROWW": 102,  # bits of the row word in use (contract 3.2)
    "META_W": 52,  # bits of a row's queued metadata: row, e, matrix, 4 flags
    "HI_SHIFT": 4,  # the head's high nibble weighs 16
    "TB_ROWS_MAX": 64,  # longest run a module testbench drives
    "NP": 2,  # lane groups of the engine (the collector's inputs): toy-B's P (24 at l1b)
    "ST_W": 8,  # a done token's status bits (kernel contract 3.2 S2)
    "RCNT_W": 32,  # bits of the real rows a run wrote (the done token's value)
    "RUNQ_W": 5,  # bits of the runs a task of the split engine has passed on and not seen end (at most ROWQ + 1 in a lane group)
    "CALL_W": 32,  # bits of the commands a kernel call sends the engine (the END token's value)
    "TOK_W": 128,  # an S1 command word and an S2 done token (kernel contract 3.2)
    "SB_W": 38,  # derived: the delay line's payload, 2 M_W + 6 (m1, m0, 6 flags)
    "GS_SIDE_W": 5,  # flags through the group scale: cnt, frm, end, last, first
    "ACC_SIDE_W": 3,  # flags presented with a row's sum: cnt, frm, end
    "LX_W": 257,  # derived: a word of the tagged stream between the engine's tasks, BEAT_W + 1
    "DONE_W": 40,  # derived: the collector's done word as one word, ST_W + RCNT_W
    # derived (below)
    "LANES": 64,
    "GSUM_W": 18,
    "XRAM_AW": 7,
    "XRAM_W": 576,
    "MRAM_AW": 4,
    "BCNT_W": 9,
    "NCODE_W": 8,
    "SCL_W": 40,
    "TREE_STAGES": 3,
    "SB_DLY": 6,
    "LANE_LAT": 3,
    "XWORD_CODES": 32,
    "N_W": 32,
    "NP_W": 1,
}


def derive(p: dict[str, int]) -> dict[str, int]:
    """Values computed from others (applied after overrides, unless set explicitly)."""
    lanes = p["BEAT_W"] // 4
    levels = int(math.log2(p["GROUP"]))
    stages = -(-levels // p["TREE_R"])
    xram_aw = int(math.log2(p["D_IN_MAX"] // lanes))
    lane_lat = 1 + p["LANE_PIPE"]  # asp_mac_lanes: latency 1 + PIPE
    return {
        "LANES": lanes,
        "GSUM_W": p["PROD_W"] + levels,
        "XRAM_AW": xram_aw,
        "XRAM_W": lanes * p["XD_W"],
        "MRAM_AW": int(math.log2(p["D_IN_MAX"] // p["GROUP"] * p["M_W"] // p["BEAT_W"])),
        "BCNT_W": int(math.log2(2 * p["D_IN_MAX"] // lanes)) + 1,
        "NCODE_W": xram_aw + 1,
        "SCL_W": p["PROD_W"] + levels + p["M_W"] + 2 + p["HI_SHIFT"],
        "TREE_STAGES": stages,
        "SB_DLY": lane_lat + stages,
        "LANE_LAT": lane_lat,
        "XWORD_CODES": p["BEAT_W"] // 8,
        "N_W": 32,
        "SB_W": 2 * p["M_W"] + 6,
        "NP_W": max(1, (p["NP"] - 1).bit_length()),  # a port index
        "LX_W": p["BEAT_W"] + 1,
        "DONE_W": p["ST_W"] + p["RCNT_W"],
    }


from agentsparse.flow.params import finalize

finalize(globals())
