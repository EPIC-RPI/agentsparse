"""Parameters of the decode kernel's memory tasks: the only place a parameter is defined.

The model dimensions are the kernel's toy-D configuration (decode-kernel,
contract.md section 4, model/dk_config.py ``toy-D``), which reaches what toy-B cannot:
``HEAD_DIM = 64`` (the attention unit's, whole-beat K/V writes), ``P = 3`` (padding
rows). They are build constants of the row readers (``g_rd``, ``r_rd``, ``e_rd``) and of
the dump writer (``p_wr``), whose offsets follow from them; the l1b point is
``--set N_LAYERS=16 D_MODEL=2048 D_FF=8192 N_HEADS=32 N_KV=8 VOCAB=128256``. Every counter and
address of the tasks is 32 or 64 bits wide whatever the dimensions, so the cost of a task
hardly depends on them.

Override for one run without editing this file: `asp regress --set NAME=VALUE`, or
ASP_PARAMS='{"NAME": VALUE}'.
"""

PARAMS: dict[str, int] = {
    # model dimensions (kernel contract section 4, toy-D)
    "N_LAYERS": 2,  # layers (the kernel contract's L)
    "D_MODEL": 512,  # model width
    "D_FF": 1024,  # MLP width
    "N_HEADS": 8,  # query heads
    "N_KV": 2,  # KV heads
    "HEAD_DIM": 64,  # head width, the attention unit's D
    "VOCAB": 512,  # vocabulary
    "PAGE_T": 16,  # tokens a raw K/V page (the kernel contract's T)
    "BEAT_W": 256,  # bits of an AXI beat on every port of the kernel
    "W_E": 16,  # f32 lanes of a 512-bit vector word (S36, S37, S29)
    # memory-task build parameters (this study, contract section 4)
    "KV_RQ": 32,  # kv_mem: read requests it holds between issue and last response
    "KV_WQ": 8,  # kv_mem: write bursts it holds between issue and response
    "KV_MAX_BEATS": 16,  # kv_mem: beats a read request may ask (the unit's MAX_BURST)
    "RMUX_E": 1,  # attention engines (contract E); attn_rmux serves N_KV / E ports
    "KV_BOUND": 0,  # kv_mem: 1 checks the per-port bound itself (C10 gives it to attn_rmux)
    # unit ids of the S2 done token (kernel contract 2.3; the kernel study owns the id
    # space: model/dk_graph.py at 455e468 gives e_rd 21 and the kvtab reader, kt_rd here
    # t_rd, 22)
    "UNIT_KV_APP": 10,
    "UNIT_KV_MEM": 11,
    "UNIT_RMUX": 13,
    "UNIT_PROBE": 17,
    "UNIT_G_RD": 18,
    "UNIT_R_RD": 19,
    "UNIT_E_RD": 21,
    "UNIT_T_RD": 22,
    "UNIT_SB_RD": 23,  # the small-buffer masters (kernel 2026-11-28): sb_rd on sba
    "UNIT_SB_RW": 24,  # sb_rw on sbb
    "N_STEPS_MAX": 65535,  # decode steps a call may run (contract 2.1): the tokin region
    "N_STEPS_PROBED": 512,  # steps a probed call may run (contract 2.1): the dump region
    "MAX_POS": 4096,  # positions of the rope table (toy-D 4,096; l1b 65,536)
    "TB_DEFECT": 0,  # planted defect of the negative controls (0 none; model/dk_mem.py)
    # derived
    "G_Q": 4,  # N_HEADS / N_KV
    "QKV_ROWS": 768,  # (G_Q + 2) HEAD_DIM N_KV
    "GAIN_ROWS": 5,  # 2 L + 1
    "RAW_PAGE": 2080,  # 2 T + 2 T HEAD_DIM bytes
    # the small buffers' regions (byte base, bytes; every base 4 KiB aligned), after the
    # kernel's dk_pack.small_regions: sba = emb, tokin, gains, kvtab; sbb = rope, stat, dump
    "SBA_EMB_BASE": 0, "SBA_EMB_BYTES": 278528,
    "SBA_TOK_BASE": 278528, "SBA_TOK_BYTES": 262140,
    "SBA_GAIN_BASE": 540672, "SBA_GAIN_BYTES": 10240,
    "SBA_TAB_BASE": 552960, "SBA_TAB_BYTES": 2560,
    "SBB_ROPE_BASE": 0, "SBB_ROPE_BYTES": 1048576,
    "SBB_STAT_BASE": 1048576, "SBB_STAT_BYTES": 4096,
    "SBB_DUMP_BASE": 1052672, "SBB_DUMP_BYTES": 6717440,
}


def derive(p: dict[str, int]) -> dict[str, int]:
    """Values computed from others (applied after overrides, unless set explicitly)."""
    g_q = p["N_HEADS"] // p["N_KV"]
    out = {"G_Q": g_q, "QKV_ROWS": (g_q + 2) * p["HEAD_DIM"] * p["N_KV"],
           "GAIN_ROWS": 2 * p["N_LAYERS"] + 1,
           "RAW_PAGE": 2 * p["PAGE_T"] + 2 * p["PAGE_T"] * p["HEAD_DIM"]}
    out.update(small_regions(p))
    return out


def small_regions(p: dict[str, int]) -> dict[str, int]:
    """The small buffers' regions, each base 4 KiB aligned and placed after the one before
    (the kernel's dk_pack.small_regions, the definition; test_sb_regions_are_the_kernels
    checks them at toy-D and l1b): ``sba`` the embedding rows (VOCAB rows of 32 + D_MODEL
    bytes), the forced tokens (N_STEPS_MAX u32), the gain rows (2 L + 1 rows of D_MODEL
    f32), the kvtab (L N_KV entries of 96 + 8 HEAD_DIM + 32 bytes); ``sbb`` the rope rows
    (MAX_POS rows of HEAD_DIM f32), the status block (4,096 bytes), the dump
    (N_STEPS_PROBED records at probe level 2)."""
    def up(x: int) -> int:
        return -(-x // 4096) * 4096
    L, D, HD = p["N_LAYERS"], p["D_MODEL"], p["HEAD_DIM"]
    G = p["N_HEADS"] // p["N_KV"]
    layer = (32 + D) + p["N_KV"] * G * HD + (32 + p["N_HEADS"] * HD) + (32 + D) + (32 + p["D_FF"])
    rec2 = 32 + (L + 1) * D * 4 + L * layer + 32 + D
    sizes_a = [("EMB", p["VOCAB"] * (32 + D)), ("TOK", 4 * p["N_STEPS_MAX"]),
               ("GAIN", (2 * L + 1) * 4 * D),
               ("TAB", L * p["N_KV"] * (96 + 8 * HD + 32))]
    sizes_b = [("ROPE", 4 * HD * p["MAX_POS"]), ("STAT", 4096),
               ("DUMP", rec2 * p["N_STEPS_PROBED"])]
    out = {}
    for pre, sizes in (("SBA", sizes_a), ("SBB", sizes_b)):
        base = 0
        for n, b in sizes:
            out[f"{pre}_{n}_BASE"], out[f"{pre}_{n}_BYTES"] = base, b
            base = up(base + b)
    return out


from agentsparse.flow.params import finalize

finalize(globals())
