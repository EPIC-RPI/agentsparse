"""The test cases of the memory tasks: commands and requests against the kernel
emulator's own images (``kernel_src``), and every stream's expected words from the golden
(``dk_mem``). Shared by the C testbench's vectors (``gen_vectors.py``), the TAPA runs and
the back-pressure check (``tapa/gen_tapa.py``) and the golden tests.

Every case is ``(task, Job, memory images, scalars)``. Stream widths (bits) are those of
the contract's words; ``WIDTH`` names them.
"""

from __future__ import annotations

from functools import lru_cache

import dk_mem as M
import kernel_src
import numpy as np
from config import PARAMS

WIDTH = {"cmd": 128, "done": 128, "ra": 64, "rd": 256, "wb": 257, "mreq": 72, "mrsp": 259,
         "aw": 64, "w": 289, "b": 8, "mdone": 128, "wa": 64, "wd": 256, "wr": 8, "tok": 257,
         "ack": 32, "out": 513, "row": 257, "tokin": 32, "ta": 64, "td": 32, "areq": 72,
         "arsp": 259, "rdone": 128, "mreq0": 72, "mreq1": 72, "mrsp0": 259, "mrsp1": 259,
         "mdone0": 128, "mdone1": 128, "pr_h": 513, "pr_tap": 257, "pr_q": 257,
         "pr_tok": 256, "pr_tokin": 32, "tab": 257,
         "req0": 257, "req1": 257, "req2": 257, "rsp0": 257, "rsp1": 257, "rsp2": 257,
         "cmd_e": 128, "cmd_g": 128, "cmd_t": 128, "cmd_r": 128, "cmd_p": 128,
         "e_done": 128, "g_done": 128, "t_done": 128, "r_done": 128, "p_done": 128,
         "gain": 513, "rope": 513,
         "xqa": 52, "xqb": 257, "xrsp": 257}  # the split masters' link: tagged requests, answers

#: per task: its input streams and output streams (the memory channels included)
PORTS = {
    "w_rd": (["cmd", "rd"], ["ra", "wb"]),
    "kv_mem": (["mreq", "aw", "w", "rd", "wr"], ["mrsp", "b", "mdone", "ra", "wa", "wd"]),
    "kv_app": (["cmd", "tok", "b"], ["done", "ack", "aw", "w"]),
    "g_rd": (["cmd", "rd"], ["done", "ra", "out"]),
    "r_rd": (["cmd", "rd"], ["done", "ra", "out"]),
    "e_rd": (["cmd", "rd", "td"], ["done", "row", "tokin", "ra", "ta"]),
    "kv_join": (["cmd", "tok", "mreq"], ["done", "ack", "mrsp", "mdone"]),
    "t_rd": (["cmd", "rd"], ["done", "ra", "tab"]),
    "p_wr": (["cmd", "pr_h", "pr_tap", "pr_q", "pr_tok", "pr_tokin", "wr"],
             ["done", "wa", "wd"]),
    "rmux": (["areq", "mrsp0", "mrsp1"], ["arsp", "rdone", "mdone0", "mdone1", "mreq0",
                                           "mreq1"]),
    "sb_rd": (["req0", "req1", "req2", "rd"], ["rsp0", "rsp1", "rsp2", "ra", "xqa", "xrsp"]),
    "sb_rw": (["req0", "req1", "req2", "rd", "wr"],
              ["rsp0", "rsp1", "rsp2", "ra", "wa", "wd", "xqb", "xrsp"]),
    "sba_join": (["cmd_e", "cmd_g", "cmd_t"],
                 ["e_done", "row", "tokin", "g_done", "gain", "t_done", "tab"]),
    "sba_gate": (["cmd_e", "cmd_t"], ["e_done", "g_done", "gain", "t_done", "tab"]),
    "sbb_race": (["cmd_p", "pr_tap", "req2"], ["r_done", "rope", "p_done", "rsp2"]),
    "sbb_join": (["cmd_r", "cmd_p", "pr_h", "pr_tap", "pr_q", "pr_tok", "pr_tokin", "req2"],
                 ["r_done", "rope", "p_done", "rsp2"]),
}


def _layer_bases(cfg) -> dict[tuple[str, int], tuple[int, int]]:
    """``(matrix, layer) -> (base beat, beats)`` on every port (contract 3.6)."""
    pb = cfg.port_beats()
    out, at = {}, 0
    for ly in range(cfg.L):
        for name, *_ in cfg.matrices():
            out[(name, ly)] = (at, pb[name])
            at += pb[name]
    out[("head", cfg.L)] = (at, pb["head"])
    return out


def wrd_cases() -> dict:
    k = kernel_src.load()
    cfg = k["cfg"]
    bases = _layer_bases(cfg)
    out = {}
    for port in (0, 2):
        img = k["images"][f"w_port{port}"]
        cmds = []
        for (name, ly), (b, n) in bases.items():
            arg_layer = cfg.L if name == "head" else ly
            cmds.append(M.cmd_word(1, phase=2, layer=arg_layer, arg0=b, arg1=n))
            if port == 0 and (name, ly) == ("o", 0):
                cmds.append(M.cmd_word(1, arg0=5, arg1=0))           # refused: no beats
                cmds.append(M.cmd_word(7, arg0=0, arg1=3))           # not an opcode of w_rd
                cmds.append(M.cmd_word(1, arg0=2**32 - 1, arg1=2))   # refused: past 2^32
                cmds.append(M.cmd_word(1, arg0=b, arg1=1))           # one beat
                cmds.append(M.cmd_word(1, arg0=b, arg1=3, flags=M.FLAG_VOID))  # void: a stub
        cmds.append(M.cmd_word(M.OP_END))
        out[f"wrd_p{port}"] = ("w_rd", M.w_rd_job(img, cmds), {"mem": img}, {})
    return out


def _appends(k, ly: int, j: int, t0: int, n: int, tail_base: int = 0) -> list[dict]:
    _, _, dk_kv, _, _ = kernel_src.modules()
    cfg = k["cfg"]
    hist = k["hist"][ly, :, j]
    held = dk_kv.prompt_seed(hist[:t0], cfg.T)
    out = []
    for t in range(t0, t0 + n):
        out.append({"t": t, "word": hist[t], "tail_base": tail_base, "layer": ly, "step": t - t0,
                    "held": held})
        held = dk_kv.held_after(held, t % cfg.T, int(hist[t][0]))
    return out


@lru_cache(maxsize=1)
def _long():
    return kernel_src.load.__wrapped__(1030, 30)  # appends 1030..1059: 4 KiB cuts at base 0 and 6176


def kvmem_cases() -> dict:
    _, _, dk_kv, _, _ = kernel_src.modules()
    out = {}
    for name, k, ly, j in (("kvmem_l0h1", kernel_src.load(), 0, 1),
                           ("kvmem_4k", _long(), 1, 0)):
        cfg = k["cfg"]
        img = k["kv"][f"kv{ly}_{j}"]
        n0 = k["n_prompt"]
        kv_bytes = len(img)
        # the prompt's whole pages: bytes the appends never write (the standalone graph
        # orders nothing between the two sides; the kernel orders them by its acks, C7)
        reqs = M.raw_page_requests(0, (n0 // cfg.T) * cfg.T, cfg.T, cfg.HEAD_DIM)
        rng = np.random.default_rng(11)
        for q in range(len(reqs)):  # the engine's two tags, interleaved by its frames
            reqs[q] = (reqs[q][0], reqs[q][1], int(rng.integers(0, 4)))
        if name == "kvmem_l0h1":
            reqs[3:3] = [(32, 0, 2), (64, 17, 1), (40, 1, 0), (4096 - 32, 2, 1),
                         (kv_bytes - 32, 1, 2)]
            if PARAMS["KV_BOUND"]:  # the bound is attn_rmux's (C10); built here on request
                reqs[3:3] = [(kv_bytes - 32, 2, 3), (kv_bytes, 1, 0)]
        bursts = []
        for a in _appends(k, ly, j, n0, k["n_append"]):
            bursts += dk_kv.append_bursts(0, a["t"], a["word"], cfg.T, cfg.HEAD_DIM, a["held"])
        bursts = [(a, [int.from_bytes(d[i:i + 32], "little") for i in range(0, len(d), 32)],
                   [0xFFFFFFFF] * (len(d) // 32)) for a, d, _ in bursts]
        job, after = M.kv_mem_job(img, reqs, bursts, kv_bytes)
        assert bytes(after) == k["kv_full"][f"kv{ly}_{j}"], "appends != the packer's image"
        out[name] = ("kv_mem", job, {"mem": img, "mem_after": bytes(after)},
                     {"kv_bytes": kv_bytes})
    k = kernel_src.load()
    img = k["kv"]["kv0_0"]
    kv_bytes = len(img)
    bad = [(64, [1, 2], [0xFFFFFFFF] * 2), (40, [3], [0xFFFFFFFF]),       # ok; unaligned
           (4096 - 32, [6, 7], [0xFFFFFFFF] * 2),                           # across 4 KiB
           (128, [8], [0x0000FFFF]),                                        # a partial strobe
           (160, [9, 10, 11], [0xFFFFFFFF] * 3),
           (256, [12], [0xFFFFFFFF], 2),                                    # last early
           (320, [13, 14, 15], [0xFFFFFFFF] * 3, 2)]                        # last late
    bad.insert(2, (kv_bytes - 32, [4, 5], [0xFFFFFFFF] * 2))               # past the buffer
    bad.insert(3, ((1 << 28) | 64, [4], [0xFFFFFFFF]))                      # port tag left in
    job, after = M.kv_mem_job(img, [(2048, 4, 1), (4064, 2, 0)], bad, kv_bytes)
    out["kvmem_wbad"] = ("kv_mem", job, {"mem": img, "mem_after": bytes(after)},
                         {"kv_bytes": kv_bytes})
    return out


def kvapp_cases() -> dict:
    _, _, dk_kv, _, _ = kernel_src.modules()
    out = {}
    k = kernel_src.load()
    cfg = k["cfg"]
    for name, kk, ly, j, base in (("kvapp_l0h1", k, 0, 1, 0), ("kvapp_4k", _long(), 1, 0, 0),
                                  ("kvapp_b6176", _long(), 0, 1, TAIL_SINK)):
        apps = _appends(kk, ly, j, kk["n_prompt"], kk["n_append"], base)
        kvb = base + len(kk["kv"][f"kv{ly}_{j}"])
        job = M.kv_app_job(apps, dk_kv, cfg.T, cfg.HEAD_DIM,
                           extra_cmds=[M.cmd_word(9, phase=1, layer=ly)], kv_bytes=kvb)
        out[name] = ("kv_app", job, {}, {"kv_bytes": kvb})
    apps = _appends(k, 1, 0, k["n_prompt"], 3)
    kvb = len(k["kv"]["kv1_0"])
    job = M.kv_app_job(apps, dk_kv, cfg.T, cfg.HEAD_DIM, bresp=[0, 0, 2, 0, 0, 0, 0, 0, 0],
                       kv_bytes=kvb)
    out["kvapp_bresp"] = ("kv_app", job, {}, {"kv_bytes": kvb})
    out["kvapp_bad"] = ("kv_app", kvapp_bad(k, dk_kv), {}, {"kv_bytes": len(k["kv"]["kv0_0"])})
    return out


def kvapp_bad(k, dk_kv) -> M.Job:
    """Refused appends: a short frame (status 8), a header whose layer is not the
    command's (2), a slot whose held sv disagrees (2); nothing is written, each still
    acknowledged and answered."""
    cfg = k["cfg"]
    a = _appends(k, 0, 0, k["n_prompt"], 1)[0]
    page = (a["t"] // cfg.T) * cfg.RAW_PAGE
    words = M.kv_tok_words(a["t"], a["word"], page, 0, 0, a["held"], cfg.T, cfg.HEAD_DIM, dk_kv)
    j = M.Job()
    zeros = [0] * 6                                          # a refusing producer's frame
    cases = [(words, (8, 0), 0, M.FLAG_VOID),                # void: ack stub 8, answers 0
             (zeros, M.ST_FRAME, 0, 0),                      # sv 0: never written (8)
             (words[:5], M.ST_FRAME, 0, 0),
             (words, M.ST_CONTENT, 1, 0),                            # command layer 1
             ([words[0]] + words[1:5] + [words[5] ^ (1 << (16 * (a["t"] % cfg.T)))],
              M.ST_CONTENT, 0, 0)]
    first = 0
    for frame, st, cl, fl in cases:
        a_st, d_st = st if isinstance(st, tuple) else (st, st)
        first = first or d_st
        j.put("cmd", M.cmd_word(1, phase=1, layer=cl, step=0, flags=fl))
        for i, w in enumerate(frame):
            j.put("tok", w | (int(i == len(frame) - 1) << 256))
        j.put("ack", a_st | 0 << 8)  # the header's layer (0) and step (0)
        j.put("done", M.done_word(M.UNIT["kv_app"], d_st, 1, cl, 0))
    j.put("cmd", M.cmd_word(M.OP_END))
    j.put("aw", M.kvaw_word(0, end=True))
    j.put("done", M.done_word(M.UNIT["kv_app"], first, M.PH_END, 0, 0))  # first nonzero
    return j


TAIL_SINK = 4096 + 2080  # a tail after a 4 KiB-aligned POS region and its sink page (a review)


def kvjoin_cases() -> dict:
    """kv_app and kv_mem joined (the TAPA graph KvTop): the appends of kvapp_* written
    through kv_mem while the prompt's whole raw pages are read (pages the appends never
    touch: the read and the writes of one port are not ordered against each other, C7
    orders them through the acks)."""
    _, _, dk_kv, _, _ = kernel_src.modules()
    out = {}
    for name, k, ly, j, base in (("kvjoin_l0h1", kernel_src.load(), 0, 1, 0),
                                 ("kvjoin_4k", _long(), 1, 0, 0),
                                 ("kvjoin_b6176", _long(), 0, 1, TAIL_SINK)):
        cfg = k["cfg"]
        img = bytes(base) + k["kv"][f"kv{ly}_{j}"]
        n0 = k["n_prompt"]
        apps = _appends(k, ly, j, n0, k["n_append"], base)
        app = M.kv_app_job(apps, dk_kv, cfg.T, cfg.HEAD_DIM, kv_bytes=len(img))
        bursts = []
        for a in apps:
            for addr, d, _ in M.append_bursts_at(base, a["t"], a["word"], cfg.T, cfg.HEAD_DIM,
                                                 a["held"], dk_kv):
                bursts.append((addr, [int.from_bytes(d[i:i + 32], "little")
                                      for i in range(0, len(d), 32)], [0xFFFFFFFF] * (len(d) // 32)))
        reqs = M.raw_page_requests(base, (n0 // cfg.T) * cfg.T, cfg.T, cfg.HEAD_DIM)
        mem, after = M.kv_mem_job(img, reqs, bursts, len(img))
        assert bytes(after) == bytes(base) + k["kv_full"][f"kv{ly}_{j}"]
        if base:  # the 4 KiB rule at a tail base that is not 4 KiB aligned
            assert any(a % 4096 == 0 for a, d, _ in bursts if len(d) == 1), name  # a cut happened
        job = M.Job({"cmd": app["cmd"], "tok": app["tok"], "done": app["done"],
                     "ack": app["ack"], "mreq": mem["mreq"], "mrsp": mem["mrsp"],
                     "mdone": mem["mdone"]})
        out[name] = ("kv_join", job, {"mem": img, "mem_after": bytes(after)},
                     {"kv_bytes": len(img)})
    out["kvjoin_oob"] = kvjoin_oob(dk_kv)
    out["kvjoin_edge"] = kvjoin_edge(dk_kv)
    return out


def kvjoin_edge(dk_kv) -> tuple:
    """Contract 3.9 at edc092d: kv_bytes a 4 KiB multiple that ends inside a tail page,
    1,024 bytes past its start (the page's sv beat inside, its values not). The tail base
    is chosen so that the first append's page is that page: kv_app refuses it and every
    later append (status 5, no burst), the ones before are written; the per-burst view
    would have written part of the straddling token (asserted, to show the case bites);
    the image equals the one written by the fitting appends alone."""
    k = kernel_src.load()
    cfg = k["cfg"]
    n0 = k["n_prompt"]
    apps0 = _appends(k, 0, 1, n0, k["n_append"])
    # the page of the second append's token, placed at 3,072 mod 4,096
    t1 = apps0[0]["t"] + cfg.T - apps0[0]["t"] % cfg.T          # the next page's first token
    assert any(a["t"] == t1 for a in apps0), "the appends do not reach a second page"
    page1 = (t1 // cfg.T) * cfg.RAW_PAGE
    base = (3072 - page1) % 4096
    kv_bytes = base + page1 + 1024
    assert kv_bytes % 4096 == 0
    apps = [dict(a, tail_base=base) for a in apps0]
    img0 = bytes(base) + k["kv"]["kv0_1"]
    img = img0 + bytes(max(0, kv_bytes + 4096 - len(img0)))      # room past kv_bytes
    app = M.kv_app_job(apps, dk_kv, cfg.T, cfg.HEAD_DIM, kv_bytes=kv_bytes)
    good, split = [], False
    for a in apps:
        bs = M.append_bursts_at(base, a["t"], a["word"], cfg.T, cfg.HEAD_DIM, a["held"], dk_kv)
        inside = [addr + len(d) <= kv_bytes for addr, d, _ in bs]
        split = split or (any(inside) and not all(inside))
        if dk_kv.token_fits(base, a["t"], cfg.T, cfg.HEAD_DIM, kv_bytes):
            assert all(inside)
            good += [(addr, [int.from_bytes(d[q:q + 32], "little") for q in range(0, len(d), 32)],
                      [0xFFFFFFFF] * (len(d) // 32)) for addr, d, _ in bs]
    assert split, "no token straddles kv_bytes: the case does not test the rule"
    reqs = M.raw_page_requests(base, (n0 // cfg.T) * cfg.T, cfg.T, cfg.HEAD_DIM)
    mem, after = M.kv_mem_job(img, reqs, good, kv_bytes)
    job = M.Job({"cmd": app["cmd"], "tok": app["tok"], "done": app["done"],
                 "ack": app["ack"], "mreq": mem["mreq"], "mrsp": mem["mrsp"],
                 "mdone": mem["mdone"]})
    return ("kv_join", job, {"mem": img, "mem_after": bytes(after)}, {"kv_bytes": kv_bytes})


def kvjoin_oob(dk_kv) -> tuple:
    """a review: the second append's frame still carries the port tag (bit 28) in its page
    address, so its page passes kv_bytes: kv_app refuses it before any burst (status 5 on
    its ack and done token, contract 3.9 at edc092d) and kv_mem sees none of it; the other
    appends are written as usual (the image equals the one written without the bad
    append). kv_mem's own per-burst bound, the backstop, is kvmem_wbad's."""
    k = kernel_src.load()
    cfg = k["cfg"]
    img = k["kv"]["kv0_1"]
    n0 = k["n_prompt"]
    apps = _appends(k, 0, 1, n0, k["n_append"])
    apps[1] = dict(apps[1], tail_base=1 << 28)
    assert not dk_kv.token_fits(1 << 28, apps[1]["t"], cfg.T, cfg.HEAD_DIM, len(img))
    good = []
    for i, a in enumerate(apps):
        if i == 1:
            continue
        for addr, d, _ in M.append_bursts_at(a["tail_base"], a["t"], a["word"], cfg.T,
                                             cfg.HEAD_DIM, a["held"], dk_kv):
            good.append((addr, [int.from_bytes(d[q:q + 32], "little") for q in range(0, len(d), 32)],
                         [0xFFFFFFFF] * (len(d) // 32)))
    app = M.kv_app_job(apps, dk_kv, cfg.T, cfg.HEAD_DIM, kv_bytes=len(img))
    reqs = M.raw_page_requests(0, (n0 // cfg.T) * cfg.T, cfg.T, cfg.HEAD_DIM)
    mem, after = M.kv_mem_job(img, reqs, good, len(img))
    assert app["done"][1] >> 72 & 0xFF == M.ST_WRITE
    assert len(app["aw"]) - 1 == len(good)          # no burst of the refused append
    job = M.Job({"cmd": app["cmd"], "tok": app["tok"], "done": app["done"],
                 "ack": app["ack"], "mreq": mem["mreq"], "mrsp": mem["mrsp"],
                 "mdone": mem["mdone"]})
    return ("kv_join", job, {"mem": img, "mem_after": bytes(after)}, {"kv_bytes": len(img)})


def rmux_cases() -> dict:
    """attn_rmux of engine 0 at E = 1 (both K/V ports of toy-D layer 0) with a kv_mem on
    each port: the two ports' whole prompt pages, interleaved request by request as two
    frames in flight would (C10: the port in addr[30:28]), and requests the router refuses
    (port 2 >= N_KV, past kv_bytes, a bit above 30; and, since a review, the shapes kv_mem
    could not serve: across 4 KiB, unaligned, 0 and 17 beats).
    The first rdone word's value (cycles with a request outstanding) is not checked."""
    k = kernel_src.load()
    cfg = k["cfg"]
    imgs = [k["kv"]["kv0_0"], k["kv"]["kv0_1"]]
    kv_bytes = len(imgs[0])
    n0 = (k["n_prompt"] // cfg.T) * cfg.T
    a = M.raw_page_requests(0, n0, cfg.T, cfg.HEAD_DIM)
    reqs = []
    for i in range(len(a)):
        reqs.append(((0 << 28) | a[i][0], a[i][1], 0))
        reqs.append(((1 << 28) | a[i][0], a[i][1], 1))
    reqs[2:2] = [((2 << 28) | 64, 2, 2), ((1 << 28) | (kv_bytes - 32), 2, 3),
                 ((1 << 31) | 64, 1, 1), ((0 << 28) | (4096 - 32), 2, 0),
                 ((1 << 28) | (kv_bytes - 32), 1, 2), ((0 << 28) | 0x50, 2, 1),
                 ((1 << 28) | 64, 0, 3), ((0 << 28) | 64, 17, 2)]
    job, mems = M.rmux_job(reqs, imgs, 0, kv_bytes)
    mi = job.streams["rdone"].index(None)            # END counter 0: not predicted
    job.streams["rdone"][mi] = M.done_word(M.UNIT["rmux"], 0, M.PH_END, 0, 0)
    for i, m in enumerate(mems):
        job.streams[f"mdone{i}"] = m["mdone"]
    return {"rmux": ("rmux", job, {"mem0": imgs[0], "mem1": imgs[1]},
                     {"kv_bytes": kv_bytes, "eng": 0, "mask_rdone": mi})}


def _pwr_inputs(probe: int, rng) -> tuple[list[int], dict]:
    """p_wr's commands and frames at one probe level (pwr_cases), ending with END."""
    P = PARAMS
    L, W = P["N_LAYERS"], P["W_E"]
    bits = lambda n: int.from_bytes(rng.bytes(n), "little")  # noqa: E731
    sites = [P["D_MODEL"], P["N_HEADS"] * P["HEAD_DIM"], P["D_MODEL"], P["D_FF"], P["D_MODEL"]]
    cmds, fr = [], {"pr_h": [], "pr_tap": [], "pr_q": [], "pr_tok": [], "pr_tokin": []}
    for step in range(2):
        cmds.append(M.cmd_word(1, phase=0, step=step))
        fr["pr_tokin"].append(int(rng.integers(0, P["VOCAB"])))
        for ly in range(L):
            cmds.append(M.cmd_word(2, phase=1, layer=ly, step=step))
            fr["pr_h"].append([bits(64) for _ in range(P["D_MODEL"] // W)])
            for site in (0, 1, 2, 3):
                if site == 1:
                    cmds.append(M.cmd_word(4, phase=1, layer=ly, step=step))
                    for _ in range(P["N_KV"]):
                        fr["pr_q"].append([bits(32) for _ in range(P["G_Q"] * P["HEAD_DIM"] // 32)])
                cmds.append(M.cmd_word(3, phase=1, layer=ly, step=step, arg0=site))
                fr["pr_tap"].append([bits(32) for _ in range(1 + sites[site] // 32)])
        cmds.append(M.cmd_word(2, phase=5, layer=L, step=step))
        fr["pr_h"].append([bits(64) for _ in range(P["D_MODEL"] // W)])
        cmds.append(M.cmd_word(3, phase=5, layer=L, step=step, arg0=4))
        fr["pr_tap"].append([bits(32) for _ in range(1 + sites[4] // 32)])
        cmds.append(M.cmd_word(5, phase=5, layer=L, step=step))
        fr["pr_tok"].append(bits(20))
    if probe == 2:   # refusals
        cmds.append(M.cmd_word(2, phase=1, layer=0, step=1))
        fr["pr_h"].append([bits(64) for _ in range(3)])
        cmds.append(M.cmd_word(3, phase=1, layer=0, step=1, arg0=5))
        fr["pr_tap"].append([bits(32)])
        cmds.append(M.cmd_word(9, step=1))
        cmds.append(M.cmd_word(3, phase=1, layer=1, step=1, arg0=0, flags=M.FLAG_VOID))
        fr["pr_tap"].append([bits(32) for _ in range(1 + sites[0] // 32)])
        cmds.append(M.cmd_word(5, phase=5, layer=L, step=0, flags=M.FLAG_VOID))
        fr["pr_tok"].append(bits(20))
        cmds.append(M.cmd_word(3, phase=1, layer=1, step=1, arg0=2))       # a stub
        fr["pr_tap"].append([0])
        cmds.append(M.cmd_word(1, phase=0, step=1))                       # S33's stub
        fr["pr_tokin"].append(0xFFFFFFFF)
        cmds.append(M.cmd_word(5, phase=5, layer=L, step=1))              # S32's stub
        fr["pr_tok"].append(1 << 255)
    cmds.append(M.cmd_word(M.OP_END))
    return cmds, fr


def pwr_cases() -> dict:
    """p_wr at probe levels 2, 1 and 0: two steps of the kernel's probe commands (contract
    2.3: TOKIN, BLOCK_IN per layer, the taps and query codes per layer, the head tap,
    TOKEN) with seeded frame contents of the right lengths (the writer moves bits; their
    values are the other tasks'), plus refusals: a short block_in frame (8), a tap of
    site 5 (7), an opcode p_wr does not have (7), and at the lower levels the commands
    the record has no room for (7, their frames still read)."""
    rng = np.random.default_rng(23)
    out = {}
    for probe in (2, 1, 0):
        cmds, fr = _pwr_inputs(probe, rng)
        job, img = M.p_wr_job(cmds, fr, probe, 2)
        out[f"pwr_p{probe}"] = ("p_wr", job, {"mem": bytes(len(img)), "mem_after": bytes(img)},
                                {"probe": probe})
    return out


def _trd_cmds(k) -> list[int]:
    cfg = k["cfg"]
    nb = cfg.N_KV * cfg.KVTAB_STRIDE // 32
    cmds = [M.cmd_word(1, phase=1, layer=ly, arg0=ly, arg1=nb) for ly in range(cfg.L)]
    cmds += [M.cmd_word(1, arg0=cfg.L, arg1=nb), M.cmd_word(1, arg0=0, arg1=nb - 1),
             M.cmd_word(1, arg0=1, arg1=nb, flags=M.FLAG_VOID), M.cmd_word(6),
             M.cmd_word(1, arg0=1, arg1=nb), M.cmd_word(M.OP_END)]
    return cmds


def trd_cases() -> dict:
    """t_rd on the packer's kvtab (with the held-beat seeds of the prompt, K1): both layers,
    then a layer past L, a wrong count, a void command and an opcode t_rd does not have."""
    k = kernel_src.load()
    tab = k["kv"]["kvtab"]
    return {"trd": ("t_rd", M.t_rd_job(tab, _trd_cmds(k)), {"mem": tab}, {})}


def _rowrd_cmds(k) -> tuple[list[int], list[int]]:
    cfg = k["cfg"]
    D, HD = cfg.D_MODEL, cfg.HEAD_DIM
    g = [M.cmd_word(1, phase=1, layer=r // 2, arg0=r, arg1=D) for r in range(2 * cfg.L + 1)]
    g += [M.cmd_word(1, arg0=2 * cfg.L + 1, arg1=D),   # refused: no such row
          M.cmd_word(1, arg0=0, arg1=D - 16),          # refused: not the row length
          M.cmd_word(3), M.cmd_word(1, arg0=3, arg1=D, flags=M.FLAG_VOID),
          M.cmd_word(1, arg0=3, arg1=D), M.cmd_word(M.OP_END)]
    r = [M.cmd_word(1, phase=1, step=s, arg0=1000 + s, arg1=HD) for s in (0, 1, 7, 4095)]
    r += [M.cmd_word(1, step=2, arg1=HD + 16), M.cmd_word(2),
          M.cmd_word(1, step=5, arg1=HD, flags=M.FLAG_VOID), M.cmd_word(1, step=3, arg1=HD),
          M.cmd_word(M.OP_END)]
    return g, r


def rowrd_cases() -> dict:
    k = kernel_src.load()
    cfg = k["cfg"]
    D, HD = cfg.D_MODEL, cfg.HEAD_DIM
    g, r = _rowrd_cmds(k)
    return {"grd": ("g_rd", M.row_rd_job(k["images"]["gains"], g, "g_rd", D, False,
                                          2 * cfg.L + 1), {"mem": k["images"]["gains"]}, {}),
            "rrd": ("r_rd", M.row_rd_job(k["images"]["rope"], r, "r_rd", HD, True, 0),
                    {"mem": k["images"]["rope"]}, {})}


def _erd_cmds(k) -> tuple[list[int], list[int]]:
    cfg = k["cfg"]
    forced = [int(t) for t in k["tokens"][:8]] + [cfg.VOCAB + 3]
    cmds = [M.cmd_word(1, arg0=0), M.cmd_word(1, step=1, arg0=cfg.VOCAB - 1),
            M.cmd_word(1, step=2, arg0=cfg.VOCAB),                       # refused token
            M.cmd_word(1, step=3, arg0=9, flags=M.FLAG_FORCED),          # forced[3]
            M.cmd_word(1, step=8, arg0=9, flags=M.FLAG_FORCED),          # forced, refused
            M.cmd_word(4), M.cmd_word(1, step=6, arg0=3, flags=M.FLAG_VOID),
            M.cmd_word(1, step=5, flags=M.FLAG_FORCED), M.cmd_word(M.OP_END)]
    return forced, cmds


def erd_cases() -> dict:
    k = kernel_src.load()
    forced, cmds = _erd_cmds(k)
    tokin = np.array(forced, dtype="<u4").tobytes()
    return {"erd": ("e_rd", M.e_rd_job(k["images"]["emb"], forced, cmds),
                    {"mem": k["images"]["emb"], "tok": tokin}, {})}


# ---------------------------------------------------------------------------- sb_rd, sb_rw


def _sba_image(k, forced: list[int]) -> bytes:
    """sba laid out as its regions: the packer's emb, the forced tokens (u32), gains and
    kvtab, each at its region's base (model/config.py small_regions)."""
    P = PARAMS
    img = bytearray(P["SBA_TAB_BASE"] + P["SBA_TAB_BYTES"])
    for base, data in ((P["SBA_EMB_BASE"], k["images"]["emb"]),
                       (P["SBA_TOK_BASE"], np.array(forced, dtype="<u4").tobytes()),
                       (P["SBA_GAIN_BASE"], k["images"]["gains"]),
                       (P["SBA_TAB_BASE"], k["kv"]["kvtab"])):
        img[base:base + len(data)] = data
    return bytes(img)


def _sbb_image(k, dump_bytes: int) -> bytes:
    """sbb laid out as its regions: the packer's rope rows, a seeded status block, the first
    ``dump_bytes`` of the dump (zeros)."""
    P = PARAMS
    rng = np.random.default_rng(41)
    img = bytearray(P["SBB_DUMP_BASE"] + dump_bytes)
    rope = k["images"]["rope"]
    img[P["SBB_ROPE_BASE"]:P["SBB_ROPE_BASE"] + len(rope)] = rope
    img[P["SBB_STAT_BASE"]:P["SBB_STAT_BASE"] + 4096] = rng.bytes(4096)
    return bytes(img)


def _wdata(rng, n: int) -> list[int]:
    return [int.from_bytes(rng.bytes(32), "little") for _ in range(n)]


XQ = {0: "xqa", 1: "xqb"}  # the tagged-request stream's file name on sba, sbb


def sb_case(m: int, reqs: list[list[dict]], image: bytes) -> tuple[M.Job, bytearray]:
    """A small-buffer master case: the mux's golden (what the clients and the memory see)
    with the split's link streams beside it (``xqa`` / ``xqb`` the arbiter's tagged
    requests, ``xrsp`` the server's answers). The arbiter and the server composed must give
    the mux's words on every stream the mux has, and its image."""
    j, after = M.sb_mux_job(m, reqs, image)
    s, after2 = M.sb_split_job(m, [j[f"req{c}"] for c in range(M.SB_CLIENTS)], image)
    for name in set(j.streams) | set(s.streams) - {"xreq", "xrsp"}:
        assert s[name] == j[name], f"split != mux on {name}"
    assert after2 == after, "split != mux on the image"
    j.streams[XQ[m]] = s["xreq"]
    j.streams["xrsp"] = s["xrsp"]
    return j, after


def sb_cases() -> dict:
    """The small-buffer masters alone (every client's requests waiting; the golden serves
    them round-robin from client 0), and joined with their clients (TAPA only):
    - sbrd_mix: each client's own reads (an embedding row, a forced-token beat, a gain row,
      a layer's kvtab), and the refusals, status 9 with zero beats: a read across the
      emb / tokin boundary (two regions of one client), not beat aligned, of zero beats,
      in another client's region, past the kvtab; a write to the read-only sba (its data
      dropped).
    - sbrw_mix: RoPE row reads and a write by the RoPE reader (9: only the stat and
      dump clients write); dump writes and their read-back; a write frame one word
      short and one two words long (status 8, the words within `beats` written); a dump
      client's write into the status block (9); the stat client's writes, its read after
      them, a write header with no data (8) and a zero-beat read (9).
    - sbrd_c0, sbrd_c2, sbrw_c2: one client alone (the back-pressure check, whose memory order
      must not depend on the interleaving).
    - sba_join, sbb_join: e_rd_sb, g_rd_sb, t_rd_sb with sb_rd; r_rd_sb, p_wr_sb and a
      stat stand-in with sb_rw: the clients' outputs equal the per-task forms' goldens on
      the same tables (erd, grd, trd, rrd, pwr_p2 commands), and the image after."""
    P = PARAMS
    k = kernel_src.load()
    cfg = k["cfg"]
    rng = np.random.default_rng(37)
    out = {}
    forced = [int(t) for t in k["tokens"][:8]] + [cfg.VOCAB + 3]
    sba = _sba_image(k, forced)
    eb, tb_, gb, ab = P["SBA_EMB_BASE"], P["SBA_TOK_BASE"], P["SBA_GAIN_BASE"], P["SBA_TAB_BASE"]
    rb = 1 + P["D_MODEL"] // 32
    tab = P["N_KV"] * (96 + 8 * P["HEAD_DIM"] + 32) // 32
    R = lambda off, n: {"off": off, "beats": n, "write": False}  # noqa: E731
    c0 = [R(eb + 3 * 32 * rb, rb), R(tb_, 1), R(tb_ - 32, 2), R(eb + 16, 1), R(eb, 0),
          R(eb + 5 * 32 * rb, rb)]
    c1 = [R(gb + 2 * 4 * P["D_MODEL"], 4 * P["D_MODEL"] // 32), R(ab, 1),
          {"off": gb, "beats": 2, "write": True, "data": _wdata(rng, 2)},
          R(gb, 4 * P["D_MODEL"] // 32)]
    c2 = [R(ab + 32 * tab, tab), R(ab + 32 * tab, tab + 1), R(ab, tab)]
    job, _ = sb_case(0, [c0, c1, c2], sba)
    out["sbrd_mix"] = ("sb_rd", job, {"mem": sba}, {})
    job, _ = sb_case(0, [c0, [], []], sba)
    out["sbrd_c0"] = ("sb_rd", job, {"mem": sba}, {})
    job, _ = sb_case(0, [[], [], c2], sba)  # client 2 alone: its route under back-pressure
    out["sbrd_c2"] = ("sb_rd", job, {"mem": sba}, {})
    # the split's cases (2026-11-28): interleaved clients with a refused request between two
    # good ones and a client that ends while the others still ask; one emb row and one gain
    # row alone (cycles, old path against new); the stalled-consumer case (tapa/stall.sh
    # gates client 1's request behind client 0's grant, so it waits while client 0's
    # answer is held up)
    gr = 4 * P["D_MODEL"] // 32  # a gain row's beats
    i0 = [R(eb + 7 * 32 * rb, rb), R(tb_ + 32, 1), R(eb + 2 * 32 * rb, rb)]
    i1 = [R(gb + 1 * 4 * P["D_MODEL"], gr), R(ab, 1), R(gb + 3 * 4 * P["D_MODEL"], gr)]
    i2 = [R(ab + 32 * tab, tab), R(ab, 0)]
    job, _ = sb_case(0, [i0, i1, i2], sba)
    out["sbrd_inter"] = ("sb_rd", job, {"mem": sba}, {})
    job, _ = sb_case(0, [[R(eb + 7 * 32 * rb, rb)], [], []], sba)
    out["sbrd_emb1"] = ("sb_rd", job, {"mem": sba}, {})
    job, _ = sb_case(0, [[], [R(gb + 1 * 4 * P["D_MODEL"], gr)], []], sba)
    out["sbrd_gain1"] = ("sb_rd", job, {"mem": sba}, {})
    job, _ = sb_case(0, [[R(eb + 7 * 32 * rb, rb)], [R(gb + 1 * 4 * P["D_MODEL"], gr)], []], sba)
    out["sbrd_stall"] = ("sb_rd", job, {"mem": sba}, {})
    # sbb
    lay, rec = M.p_layout(2)
    sbb = _sbb_image(k, 2 * rec)
    ro, st, du = P["SBB_ROPE_BASE"], P["SBB_STAT_BASE"], P["SBB_DUMP_BASE"]
    rw = 4 * P["HEAD_DIM"] // 32
    W = lambda off, n, d, **kw: {"off": off, "beats": n, "write": True, "data": d, **kw}  # noqa: E731
    d3 = _wdata(rng, 3)
    b0 = [R(ro + 5 * 32 * rw, rw), R(ro + 4095 * 32 * rw, rw), R(ro, rw),
          W(ro, 1, _wdata(rng, 1))]                    # the reader may not write: 9
    b1 = [W(du, 3, d3), R(du, 3), W(du + 96, 3, _wdata(rng, 2)),
          W(du + 192, 2, _wdata(rng, 4)), W(st, 1, _wdata(rng, 1)), R(du + 96, 4)]
    b2 = [W(st, 4, _wdata(rng, 4)), R(st, 4), W(st + 128, 1, [], hdr_last=True),
          R(st, 0), W(st + 4096 - 32, 2, _wdata(rng, 2)), R(st + 64, 2)]
    job, after = sb_case(1, [b0, b1, b2], sbb)
    out["sbrw_mix"] = ("sb_rw", job, {"mem": sbb, "mem_after": bytes(after)}, {})
    job, after = sb_case(1, [[], [], b2], sbb)
    out["sbrw_c2"] = ("sb_rw", job, {"mem": sbb, "mem_after": bytes(after)}, {})
    # the split's cases: interleaved (a refused write between two good ones), stalled consumer
    j0 = [R(ro + 9 * 32 * rw, rw), R(ro + 4096 * 32 * rw, rw), R(ro + 3 * 32 * rw, rw)]
    j1 = [W(du + 288, 3, _wdata(rng, 3)), W(st + 32, 1, _wdata(rng, 1)), W(du + 384, 2, _wdata(rng, 2))]
    j2 = [W(st + 256, 2, _wdata(rng, 2)), R(st + 256, 2)]
    job, after = sb_case(1, [j0, j1, j2], sbb)
    out["sbrw_inter"] = ("sb_rw", job, {"mem": sbb, "mem_after": bytes(after)}, {})
    job, after = sb_case(1, [[R(ro + 9 * 32 * rw, rw)], [W(du + 288, 3, _wdata(rng, 3))], []], sbb)
    out["sbrw_stall"] = ("sb_rw", job, {"mem": sbb, "mem_after": bytes(after)}, {})
    # joined: the clients' commands of the per-task cases
    _, e_cmds = _erd_cmds(k)
    g_cmds, r_cmds = _rowrd_cmds(k)
    t_cmds = _trd_cmds(k)
    r9 = P["TB_DEFECT"] == 10  # every read refused: the clients' stubs (contract 3.10)
    e = M.e_rd_job(k["images"]["emb"], forced, e_cmds, refused9=r9)
    g = M.row_rd_job(k["images"]["gains"], g_cmds, "g_rd", cfg.D_MODEL, False, 2 * cfg.L + 1,
                     refused9=r9)
    t = M.t_rd_job(k["kv"]["kvtab"], t_cmds, refused9=r9)
    job = M.Job({"cmd_e": e["cmd"], "e_done": e["done"], "row": e["row"], "tokin": e["tokin"],
                 "cmd_g": g["cmd"], "g_done": g["done"], "gain": g["out"],
                 "cmd_t": t["cmd"], "t_done": t["done"], "tab": t["tab"]})
    out["sba_join"] = ("sba_join", job, {"mem": sba, "mem_after": sba}, {})
    # the order rule's deadlock (tapa SbaGateTop): t_rd's layer 0, g_rd's row 0 sent by the
    # gate after t_rd's first entry
    e = M.e_rd_job(k["images"]["emb"], forced, [M.cmd_word(M.OP_END)])
    t = M.t_rd_job(k["kv"]["kvtab"], [M.cmd_word(1, arg0=0, arg1=tab), M.cmd_word(M.OP_END)])
    g = M.row_rd_job(k["images"]["gains"], [M.cmd_word(1, arg0=0, arg1=cfg.D_MODEL),
                                            M.cmd_word(M.OP_END)], "g_rd", cfg.D_MODEL, False,
                     2 * cfg.L + 1)
    job = M.Job({"cmd_e": e["cmd"], "e_done": e["done"], "g_done": g["done"], "gain": g["out"],
                 "cmd_t": t["cmd"], "t_done": t["done"], "tab": t["tab"]})
    out["sba_gate"] = ("sba_gate", job, {"mem": sba}, {})
    r = M.row_rd_job(k["images"]["rope"], r_cmds, "r_rd", cfg.HEAD_DIM, True, 0, refused9=r9)
    p_cmds, fr = _pwr_inputs(2, np.random.default_rng(23))
    pj, dump = M.p_wr_job(p_cmds, fr, 2, 2, sb=True)
    sj, after = M.sb_mux_job(1, [[], [], b2], sbb)
    after[du:du + len(dump)] = dump
    job = M.Job({"cmd_r": r["cmd"], "r_done": r["done"], "rope": r["out"],
                 "cmd_p": pj["cmd"], "p_done": pj["done"], "pr_h": pj["pr_h"],
                 "pr_tap": pj["pr_tap"], "pr_q": pj["pr_q"], "pr_tok": pj["pr_tok"],
                 "pr_tokin": pj["pr_tokin"], "req2": sj["req2"], "rsp2": sj["rsp2"]})
    out["sbb_join"] = ("sbb_join", job, {"mem": sbb, "mem_after": bytes(after)}, {"probe": 2})
    # the write race (tapa SbbRaceTop): p_wr's tap frame depends on r_rd's row through sbb
    want = 1 + P["D_MODEL"] // 32
    frame = _wdata(np.random.default_rng(61), want)
    pj, dump = M.p_wr_job([M.cmd_word(3, phase=1, layer=0, step=0, arg0=0), M.cmd_word(M.OP_END)],
                          {"pr_tap": [frame]}, 2, 1, sb=True)
    r = M.row_rd_job(k["images"]["rope"], [M.cmd_word(1, step=3, arg1=cfg.HEAD_DIM),
                                           M.cmd_word(M.OP_END)], "r_rd", cfg.HEAD_DIM, True, 0)
    sj, after = M.sb_mux_job(1, [[], [], []], sbb)
    after[du:du + len(dump)] = dump
    job = M.Job({"cmd_p": pj["cmd"], "pr_tap": pj["pr_tap"], "req2": sj["req2"],
                 "r_done": r["done"], "rope": r["out"], "p_done": pj["done"], "rsp2": sj["rsp2"]})
    out["sbb_race"] = ("sbb_race", job, {"mem": sbb, "mem_after": bytes(after)}, {"probe": 2})
    return out


def sb_shape_cases() -> dict:
    """The joined small-buffer cases at the parameters in force (``DK_SHAPE`` set; the l1b
    point: ``ASP_PARAMS`` with the l1b dimensions), on seeded tables of that shape instead of
    the toy packer's: embedding rows 0 .. 127 seeded (the rest of the region zeros, never
    read), the forced tokens, every gain row, the whole kvtab and rope table, the dump of
    two probed steps; commands as the toy cases' at these dimensions."""
    from types import SimpleNamespace

    P = PARAMS
    rng = np.random.default_rng(53)
    L, D, HD = P["N_LAYERS"], P["D_MODEL"], P["HEAD_DIM"]
    cfg = SimpleNamespace(L=L, D_MODEL=D, HEAD_DIM=HD, VOCAB=P["VOCAB"], N_KV=P["N_KV"],
                          KVTAB_STRIDE=96 + 8 * HD + 32)
    row = 32 + D
    emb = rng.bytes(128 * row)
    gains = rng.bytes((2 * L + 1) * 4 * D)
    kvtab = rng.bytes(L * P["N_KV"] * cfg.KVTAB_STRIDE)
    rope = rng.bytes(4 * HD * P["MAX_POS"])
    forced = [int(x) for x in rng.integers(0, 128, 8)] + [P["VOCAB"] + 3]
    k = {"cfg": cfg, "tokens": forced[:8]}
    sba = bytearray(P["SBA_TAB_BASE"] + P["SBA_TAB_BYTES"])
    for base, data in ((P["SBA_EMB_BASE"], emb),
                       (P["SBA_TOK_BASE"], np.array(forced, dtype="<u4").tobytes()),
                       (P["SBA_GAIN_BASE"], gains), (P["SBA_TAB_BASE"], kvtab)):
        sba[base:base + len(data)] = data
    e_cmds = [M.cmd_word(1, arg0=0), M.cmd_word(1, step=1, arg0=127),
              M.cmd_word(1, step=2, arg0=P["VOCAB"]),                    # refused token
              M.cmd_word(1, step=3, arg0=9, flags=M.FLAG_FORCED),
              M.cmd_word(1, step=8, arg0=9, flags=M.FLAG_FORCED),         # forced, refused
              M.cmd_word(4), M.cmd_word(1, step=6, arg0=3, flags=M.FLAG_VOID),
              M.cmd_word(1, step=5, flags=M.FLAG_FORCED), M.cmd_word(M.OP_END)]
    g_cmds, r_cmds = _rowrd_cmds(k)
    t_cmds = _trd_cmds(k)
    e = M.e_rd_job(emb, forced, e_cmds)
    g = M.row_rd_job(gains, g_cmds, "g_rd", D, False, 2 * L + 1)
    t = M.t_rd_job(kvtab, t_cmds)
    out = {}
    job = M.Job({"cmd_e": e["cmd"], "e_done": e["done"], "row": e["row"], "tokin": e["tokin"],
                 "cmd_g": g["cmd"], "g_done": g["done"], "gain": g["out"],
                 "cmd_t": t["cmd"], "t_done": t["done"], "tab": t["tab"]})
    out["sba_join_shape"] = ("sba_join", job, {"mem": bytes(sba)}, {})
    lay, rec = M.p_layout(2)
    sbb = bytearray(P["SBB_DUMP_BASE"] + 2 * rec)
    sbb[P["SBB_ROPE_BASE"]:P["SBB_ROPE_BASE"] + len(rope)] = rope
    st = P["SBB_STAT_BASE"]
    b2 = [{"off": st, "beats": 4, "write": True, "data": _wdata(rng, 4)},
          {"off": st, "beats": 4, "write": False},
          {"off": st + 4096 - 32, "beats": 2, "write": True, "data": _wdata(rng, 2)}]
    r = M.row_rd_job(rope, r_cmds, "r_rd", HD, True, 0)
    p_cmds, fr = _pwr_inputs(2, np.random.default_rng(23))
    pj, dump = M.p_wr_job(p_cmds, fr, 2, 2, sb=True)
    sj, after = M.sb_mux_job(1, [[], [], b2], bytes(sbb))
    du = P["SBB_DUMP_BASE"]
    after[du:du + len(dump)] = dump
    job = M.Job({"cmd_r": r["cmd"], "r_done": r["done"], "rope": r["out"],
                 "cmd_p": pj["cmd"], "p_done": pj["done"], "pr_h": pj["pr_h"],
                 "pr_tap": pj["pr_tap"], "pr_q": pj["pr_q"], "pr_tok": pj["pr_tok"],
                 "pr_tokin": pj["pr_tokin"], "req2": sj["req2"], "rsp2": sj["rsp2"]})
    out["sbb_join_shape"] = ("sbb_join", job, {"mem": bytes(sbb), "mem_after": bytes(after)},
                             {"probe": 2})
    return out


def all_cases() -> dict:
    import os
    if os.environ.get("DK_SHAPE"):  # the joined small-buffer cases alone, at these PARAMS
        return sb_shape_cases()
    return {**wrd_cases(), **kvmem_cases(), **kvapp_cases(), **kvjoin_cases(),
            **rmux_cases(), **rowrd_cases(), **erd_cases(), **pwr_cases(),
            **trd_cases(), **sb_cases()}


def word_bytes(stream: str) -> int:
    return -(-WIDTH[stream] // 8)


def pack_words(stream: str, words: list[int]) -> np.ndarray:
    """A stream's words as bytes, each little-endian in ``word_bytes`` bytes."""
    n = word_bytes(stream)
    return np.frombuffer(b"".join(int(w).to_bytes(n, "little") for w in words),
                         dtype=np.uint8).copy()


__all__ = ["PORTS", "WIDTH", "all_cases", "pack_words", "word_bytes"]
