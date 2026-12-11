"""This study's tasks against the kernel's error-path model (decode-kernel
``model/dk_graph.py``, pinned in study.toml [[depends]] kernel): every command's input and
output frames as the model's ``plan`` lists them, the stream ids mapped to this study's
names, framed (``words`` > 1) or one-word; and that the goldens write a stub on those
streams for a refused or void command."""

import sys

import dk_mem as M
import kernel_src
import pytest
from config import PARAMS

sys.path.insert(0, str(kernel_src.pinned_root() / "model"))
import dk_graph as G  # noqa: E402

#: (unit, op) -> {model stream: (this study's stream, direction, framed)}; the small-buffer
#: clients' request and response streams are those of their master's client index
#: (S41.c / S42.c to sb_rd, S43.c / S44.c to sb_rw; tapa/dk_mem_tasks.h, kernel 9aa2f4c)
OURS = {
    ("e_rd", "EMBED"): {"S41.0": ("req", "out", True), "S42.0": ("rsp", "in", True),
                        "S39": ("row", "out", True), "S33": ("tokin", "out", False)},
    ("g_rd", "ROW"): {"S41.1": ("req", "out", True), "S42.1": ("rsp", "in", True),
                      "S36": ("gain", "out", True)},
    ("t_rd", "ROW"): {"S41.2": ("req", "out", True), "S42.2": ("rsp", "in", True),
                      "S40": ("tab", "out", True)},
    ("r_rd", "ROW"): {"S43.0": ("req", "out", True), "S44.0": ("rsp", "in", True),
                      "S37": ("rope", "out", True)},
    ("w_rd", "STREAM"): {"S10.0": ("wb", "out", True)},
    ("kv_app", "APPEND"): {"S17.0": ("tok", "in", True), "S18.0": ("ack", "out", False)},
    ("d_probe", "TOKIN"): {"S33": ("pr_tokin", "in", False)},
    ("d_probe", "BLOCK_IN"): {"S29": ("pr_h", "in", True)},
    ("d_probe", "TAP"): {"S30": ("pr_tap", "in", True)},
    ("d_probe", "QCODES"): {"S31": ("pr_q", "in", True)},
    ("d_probe", "TOKEN"): {"S32": ("pr_tok", "in", False)},
}
SB = {("d_probe", op): {"S43.1": ("req", "out", True), "S44.1": ("rsp", "in", True)}
      for op in ("TOKIN", "BLOCK_IN", "TAP", "QCODES", "TOKEN")}
MEMORY = {"w_rd": "weights", "kv_app": "kv", "d_probe": "dump"}


@pytest.mark.parametrize("key", sorted(OURS))
def test_streams_and_memory_match_the_models_plan(key):
    unit, op = key
    g = G.Graph(L=PARAMS["N_LAYERS"], N_KV=PARAMS["N_KV"], P=3, E=1, HAD=False, n_steps=1)
    c = G.Cmd(unit, 0, op, "ATTN", 0, 0, arg={"site": 0})
    steps = G.plan(g, c)
    streams = {s[1]: (s[0], s[3] > 1) for s in steps if s[0] in ("in", "out")}
    want = {**OURS[key], **SB.get(key, {})}
    for sid, (_, d, framed) in want.items():
        assert sid in streams, (key, sid, steps)
        assert streams[sid] == (d, framed), (key, sid)
    assert len(streams) == len(want), (key, steps)
    mem = [s for s in steps if s[0] in ("read", "write")]
    if unit in MEMORY:
        assert mem and mem[0][1] == MEMORY[unit], (key, mem)
    else:
        assert not mem, (key, mem)  # a small-buffer client has no memory of its own


def test_sb_clients_and_units_are_the_kernels():
    assert G.SB_CLIENTS == {"sb_rd": ("e_rd", "g_rd", "t_rd"),
                            "sb_rw": ("r_rd", "d_probe", "dk_seq")}
    assert G.UNIT_ID["sb_rd"] == PARAMS["UNIT_SB_RD"] and G.UNIT_ID["sb_rw"] == PARAMS["UNIT_SB_RW"]


@pytest.mark.parametrize("name", ["toy-D", "l1b"])
def test_sb_regions_are_the_kernels(name):
    """model/config.py's region constants against the kernel's dk_pack.small_regions."""
    import config as Cf
    import dk_config as KC
    import dk_pack as KP
    cfg = KC.get(name)
    p = dict(Cf.PARAMS)
    if name == "l1b":
        p.update(N_LAYERS=cfg.L, D_MODEL=cfg.D_MODEL, D_FF=cfg.D_FF, N_HEADS=cfg.N_HEADS,
                 N_KV=cfg.N_KV, VOCAB=cfg.VOCAB, MAX_POS=cfg.MAX_POS)
    ours = Cf.small_regions(p)
    names = {"emb": "SBA_EMB", "tokin": "SBA_TOK", "gains": "SBA_GAIN", "kvtab": "SBA_TAB",
             "rope": "SBB_ROPE", "stat": "SBB_STAT", "dump": "SBB_DUMP"}
    for region, r in KP.small_regions(cfg).items():
        assert (ours[names[region] + "_BASE"], ours[names[region] + "_BYTES"]) == \
            (r["base"], r["bytes"]), region


def test_refused_and_void_readers_write_stubs():
    """3.9 as the model has it: a refused or void command writes a stub on each framed
    output (one word with last) and the marked word on a one-word one (S33 all ones)."""
    rb = 1 + PARAMS["D_MODEL"] // 32
    j = M.e_rd_job(bytes(32 * rb * 2), [5], [M.cmd_word(1, arg0=PARAMS["VOCAB"]),
                                         M.cmd_word(1, arg0=0, flags=M.FLAG_VOID),
                                         M.cmd_word(M.OP_END)])
    assert j["row"] == [1 << 256, 1 << 256] and j["tokin"] == [0xFFFFFFFF] * 2
    assert j["ra"] == [] and [w >> 72 & 0xFF for w in j["done"]] == [7, 0, 7]
    t = M.row_rd_job(bytes(64 * 4), [M.cmd_word(1, arg0=0, arg1=16, flags=M.FLAG_VOID),
                                     M.cmd_word(M.OP_END)], "g_rd", 16, False, 4)
    assert t["out"] == [1 << 512] and t["ra"] == [] and t["done"][0] >> 72 & 0xFF == 0
