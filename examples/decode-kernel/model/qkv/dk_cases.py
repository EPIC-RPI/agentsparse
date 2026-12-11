"""Test cases of `d_qkv`: command lists and input streams, with the golden outputs from
``dk_qkv``. ``gen_vectors.py`` writes them for the C testbench; ``test_dk_qkv.py`` checks
them against the kernel emulator's own codes.

Families (each case is one call of the task, commands until END):

- ``trace``: the emulator's own decode at the point's configuration (toy-B or toy-D):
  a prompt, then free-running steps; per (step, layer) the rotated rows the emulator
  quantised (S16), layer ``l``'s ``kvtab`` entries (S40, with the unit's descriptor
  templates and the prompt's held-beat seeds) and clean acknowledgements. The emulator's
  codes (k, v, sv, q) and ``(kappa_q, kf)`` are kept beside the case (``expect``) so the
  golden's frames are checked against them, the acceptance test of `dk-seq`'s
  replay stand-in.
- the error path (contract 3.9, `dk_graph.plan`): a void BUILD, a refused BUILD (wrong
  count), an S16 stub, a short S16 frame, a short S40 frame, an acknowledgement carrying a
  status, a BUILD at step 1 after reset (state invalid), DRAIN, an unknown opcode, a
  non-finite input;
- ``paged`` (toy-D only, the kernel study's question log, N10 of the kernel): the call of the kernel's
  ``system_toyD_sparse.toml`` (``dk_make_runs.py toyd-sparse`` seed 1: a 1,610-token
  prompt, boundary 1,600), 8 decode steps of ``DkEmulatorSparse`` with the packer's paged
  templates (``dk_pack.pack_kv_paged``: six distinct bases, ``tail_base mod 4,096 =
  2,080``, ``n_tail = N + 1 - boundary``, flags SINK, LEVELS, SIGNMAG, tiers B70) and
  seeds; the tail crosses a raw page at step 6. ``paged_far``: its first BUILD on
  templates of a call continued 1,014 tokens later (``n_tail`` 1,024, so tail token
  1,023, whose value write ``kv_app`` cuts at 4 KiB).
"""

from __future__ import annotations

import dataclasses
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import dk_qkv as Q

f32 = np.float32


@dataclass
class Case:
    name: str
    cmds: list[int]
    inputs: dict[str, list[int]]
    run: Q.Run
    expect: dict = field(default_factory=dict)


def _unit():
    from agentsparse.bridge import injector

    injector.ensure(studies=True)
    from tmi_studies.units import spa_frame

    return spa_frame


def kernel_config(p: Q.P):
    import dk_config as C

    name = {16: "toy-B", 64: "toy-D"}[p.HEAD_DIM]
    cfg = C.get(name)
    if (cfg.N_KV, cfg.G_Q, cfg.L) != (p.N_KV, p.G_Q, p.L_MAX):
        raise ValueError(f"the point is not {name}'s shape")
    return cfg


def templates(hist: dict, cfg, p: Q.P, pos0: int, capacity: int) -> dict[tuple[int, int], bytes]:
    """``kv_desc[l, j]`` as the kernel's packer writes it (``dk_pack.kv_desc``, contract
    3.5 "Frames", 3.7): the unit's descriptor of the first decode row on the tail-only
    image, layer ``l`` at ``l * KV_IMG_STRIDE`` in port ``j``'s buffer, the port in
    address bits 30:28 (C10)."""
    import dk_pack

    stride = dk_pack.kv_img_stride(cfg, capacity)
    return {(ly, j): dk_pack.kv_desc(cfg, ly, j, pos0, stride)
            for ly in range(cfg.L) for j in range(p.N_KV)}


def kvt_words(t: dict, desc: dict, seeds: dict, layer: int, p: Q.P) -> list[int]:
    raw = b""
    for j in range(p.N_KV):
        e = Q.Entry(desc[(layer, j)], f32(t["sigma"][layer, j]), f32(t["inv_sigma"][layer, j]),
                    t["s_k"][layer, j].astype(f32), t["inv_s_k"][layer, j].astype(f32),
                    seeds[(layer, j)])
        raw += Q.entry_bytes(e, p.HEAD_DIM)
    return Q.beats_of(raw)


def trace(pd: dict, n_prompt: int = 21, n_steps: int = 6, seed: int = 1) -> Case:
    """The emulator's decode at the point's configuration as one call of the task."""
    import dk_kv as K
    import dk_run_lite as R

    p = Q.params(pd)
    cfg = kernel_config(p)
    emu, m = R.emulator(cfg.name)
    toks = R.prompt(seed, cfg.VOCAB, n_prompt)
    hist, rec = R.decode(emu, m, toks, n_steps)
    pos0 = n_prompt
    prompt_hist = [{k: v[:pos0] for k, v in h.items()} for h in hist]
    desc = templates(prompt_hist, cfg, p, pos0, pos0 + n_steps)
    seeds = {(ly, j): K.prompt_seed(np.concatenate(
        [prompt_hist[ly]["sv_new"][:, j, None], prompt_hist[ly]["k_new"][:, j],
         prompt_hist[ly]["v_new"][:, j]], axis=1), p.T) for ly in range(cfg.L)
        for j in range(p.N_KV)}
    cmds, ins = [], {"qkv_r": [], "kvtab_rd": [], **{f"kv_ack{j}": [] for j in range(p.N_KV)}}
    expect = []
    for s in range(n_steps):
        for ly in range(cfg.L):
            r = rec[(pos0 + s, ly)]
            cmds.append(Q.cmd_word(Q.OP_BUILD, layer=ly, step=s, arg0=pos0 + s,
                                   arg1=p.qkv_rows))
            ins["qkv_r"] += Q.vec_words(r["y"], p.W_E)
            ins["kvtab_rd"] += kvt_words(emu.t, desc, seeds, ly, p)
            for j in range(p.N_KV):
                ins[f"kv_ack{j}"].append(Q.ack_word(0, ly, s))
            expect.append({"step": s, "layer": ly, **r})
    cmds.append(Q.cmd_word(Q.OP_END, phase=15))
    return Case("trace", cmds, ins, Q.qkv_task(cmds, ins, pd),
                {"rows": expect, "n_tail0": pos0 + 1})


def errors(pd: dict, base: Case) -> list[Case]:
    """The error path on the first two BUILDs of the trace."""
    p = Q.params(pd)
    out = []
    b0 = base.cmds[0]
    kvt = len(base.inputs["kvtab_rd"]) // (len(base.cmds) - 1)
    xw = -(-p.qkv_rows // p.W_E)

    def one(name, cmds, qkv, kt, acks, extra=None):
        ins = {"qkv_r": qkv, "kvtab_rd": kt, **{f"kv_ack{j}": acks[j] for j in range(p.N_KV)}}
        if extra:
            ins.update(extra)
        cmds = cmds + [Q.cmd_word(Q.OP_END, phase=15)]
        out.append(Case(name, cmds, ins, Q.qkv_task(cmds, ins, pd)))

    qkv0, kt0 = base.inputs["qkv_r"][:xw], base.inputs["kvtab_rd"][:kvt]
    ok = [[Q.ack_word(0, 0, 0)] for _ in range(p.N_KV)]
    stub_ack = [[Q.ack_word(8, 0, 0)]] + ok[1:]
    f = Q.cmd_fields(b0)
    void = Q.cmd_word(Q.OP_BUILD, layer=f["layer"], step=0, flags=Q.FLAG_VOID,
                      arg0=f["arg0"], arg1=f["arg1"])
    one("void", [void], [Q.stub_vec(p.W_E)], [Q.STUB_BEAT], [[Q.ack_word(0, 0, 0)]] * p.N_KV)
    one("refused", [Q.cmd_word(Q.OP_BUILD, arg0=f["arg0"], arg1=p.qkv_rows + 1)], qkv0, kt0, ok)
    one("stub_in", [b0], [Q.stub_vec(p.W_E)], kt0, ok)
    short = qkv0[:3]
    short[-1] |= 1 << (32 * p.W_E)
    one("short_qkv", [b0], short, kt0, ok)
    kts = kt0[:2]
    kts[-1] |= 1 << 256
    one("short_kvt", [b0], qkv0, kts, ok)
    one("ack_status", [b0], qkv0, kt0, stub_ack)
    one("after_reset", [Q.cmd_word(Q.OP_BUILD, step=1, arg0=f["arg0"] + 1, arg1=p.qkv_rows)],
        qkv0, kt0, ok)
    one("drain", [Q.cmd_word(Q.OP_DRAIN, phase=15, arg1=3)], [], [], [[] for _ in range(p.N_KV)])
    # 64 stub frames an engine: the l1b count at which the 1B integration's bounded FIFOs
    # closed a cycle with an engine-by-engine DRAIN against a round-by-round reader (kernel
    # contract 3.9 point 6, 2026-11-28); far more than the RTL bench's two-word FIFOs hold
    one("drain_rounds", [Q.cmd_word(Q.OP_DRAIN, phase=15, arg1=64)], [], [],
        [[] for _ in range(p.N_KV)])
    one("unknown_op", [Q.cmd_word(7)], [], [], [[] for _ in range(p.N_KV)])
    inf = list(qkv0)
    inf[0] = (inf[0] & ~0xFFFFFFFF) | 0x7F800000          # +inf in q[0, 0]
    one("nonfinite", [b0], inf, kt0, ok)
    # rows by head as they arrive (2026-11-29: d_qkv quantises a head's rows as
    # they come): a NaN value row and an infinite key row in the LAST head (found only by
    # the last head's passes), and zero maxima (codes 0, scale 1) in the first and last head
    hr = (p.G_Q + 2) * p.HEAD_DIM

    def rows(words, fix):
        out_w = list(words)
        for r, b in fix.items():
            w, ln = divmod(r, p.W_E)
            out_w[w] = (out_w[w] & ~(0xFFFFFFFF << (32 * ln))) | (b << (32 * ln))
        return out_w
    last = (p.N_KV - 1) * hr
    one("nonfinite_v", [b0], rows(qkv0, {last + hr - 1: 0x7FC00001}), kt0, ok)
    one("nonfinite_k", [b0], rows(qkv0, {last + p.G_Q * p.HEAD_DIM: 0xFF800000}), kt0, ok)
    zq = {r: 0x80000000 * (r % 2) for r in range(p.G_Q * p.HEAD_DIM)}       # +0 and -0
    zv = {last + hr - p.HEAD_DIM + c: 0x80000000 * (c % 3 == 0) for c in range(p.HEAD_DIM)}
    one("zero_heads", [b0], rows(qkv0, {**zq, **zv}), kt0, ok)
    probe = Q.cmd_word(Q.OP_BUILD, layer=f["layer"], step=0, flags=Q.FLAG_PROBE,
                       arg0=f["arg0"], arg1=f["arg1"])
    one("probe", [probe], qkv0, kt0, ok)
    return out


def _sparse_state(emu, seed: int, n: int) -> dict:
    """``emu.prefill`` of the kernel's seeded prompt, cached under the study's build
    directory (a 1,610-token prefill takes minutes); keyed by the emulator source's
    digest."""
    import hashlib
    import os
    import sys as _sys

    from agentsparse import study
    from agentsparse.bridge.system import rundir

    import dk_run_lite as R

    src = Path(_sys.modules[type(emu).__module__].__file__).read_bytes()
    key = hashlib.sha256(src).hexdigest()[:12]
    d = study.build_root(Path(__file__).resolve().parents[1]) / "paged"
    f = d / f"state_s{seed}_n{n}_{key}.npz"
    if not f.exists():
        d.mkdir(parents=True, exist_ok=True)
        st = emu.prefill(R.kernel_prompt(seed, emu.cfg.VOCAB, n))
        tmp = d / f".{f.name}.{os.getpid()}.npz"
        rundir.write_prompt_state(tmp, st)
        os.replace(tmp, f)
    return dict(rundir.read_prompt_state(f))


def trace_paged(pd: dict, n_steps: int = 8, seed: int = 1) -> Case:
    """The sparse call's decode as one call of the task (module docstring, ``paged``)."""
    import dk_pack
    import dk_run_lite as R

    p = Q.params(pd)
    cfg = kernel_config(p)
    emu, m = R.emulator("toy-D-sparse")
    sp = emu.sparse
    n = sp["n_prompt"]
    st = _sparse_state(emu, seed, n)
    hist, rec = R.decode(emu, m, R.kernel_prompt(seed, cfg.VOCAB, n), n_steps, state=st)
    words = np.concatenate([st["history.sv_new"][..., None].astype(np.int64),
                            st["history.k_new"].astype(np.int64),
                            st["history.v_new"].astype(np.int64)], axis=-1)
    ports, kv_bytes = dk_pack.pack_kv_paged(words, cfg, sp["capacity"], sp["tiers"],
                                            bytes(cfg.L * cfg.N_KV * cfg.KVTAB_STRIDE))
    tab = ports["kvtab"]
    desc, seeds = {}, {}
    for ly in range(cfg.L):
        for j in range(p.N_KV):
            e0 = (ly * p.N_KV + j) * cfg.KVTAB_STRIDE
            desc[(ly, j)] = tab[e0:e0 + 64]
            seeds[(ly, j)] = tab[e0 + 96 + 8 * p.HEAD_DIM:e0 + 128 + 8 * p.HEAD_DIM]
    cmds, ins = [], {"qkv_r": [], "kvtab_rd": [], **{f"kv_ack{j}": [] for j in range(p.N_KV)}}
    expect = []
    for s in range(n_steps):
        for ly in range(cfg.L):
            r = rec[(n + s, ly)]
            cmds.append(Q.cmd_word(Q.OP_BUILD, layer=ly, step=s, arg0=n + s, arg1=p.qkv_rows))
            ins["qkv_r"] += Q.vec_words(r["y"], p.W_E)
            ins["kvtab_rd"] += kvt_words(emu.t, desc, seeds, ly, p)
            for j in range(p.N_KV):
                ins[f"kv_ack{j}"].append(Q.ack_word(0, ly, s))
            expect.append({"step": s, "layer": ly, **r})
    cmds.append(Q.cmd_word(Q.OP_END, phase=15))
    return Case("paged", cmds, ins, Q.qkv_task(cmds, ins, pd),
                {"rows": expect, "n_tail0": n + 1 - sp["boundary"], "ports": ports,
                 "kv_bytes": kv_bytes, "hist": hist, "emu": emu, "n_prompt": n})


def paged_far(pd: dict, base: Case, n_tail: int = 1024) -> Case:
    """``paged``'s first BUILD on its templates with ``n_tail`` set as for a call continued
    ``n_tail - (N + 1 - boundary)`` tokens later (the host's template of that call; the
    seed stays the prompt's): tail token ``n_tail - 1``."""
    p = Q.params(pd)
    b0 = base.cmds[0]
    xw = -(-p.qkv_rows // p.W_E)
    raw = bytearray(Q.bytes_of(base.inputs["kvtab_rd"][:p.kvt_words]))
    for j in range(p.N_KV):
        struct.pack_into("<H", raw, j * p.stride + Q.D_N_TAIL, n_tail)
    kt = Q.beats_of(bytes(raw))
    cmds = [b0, Q.cmd_word(Q.OP_END, phase=15)]
    ins = {"qkv_r": base.inputs["qkv_r"][:xw], "kvtab_rd": kt,
           **{f"kv_ack{j}": [Q.ack_word(0, 0, 0)] for j in range(p.N_KV)}}
    return Case("paged_far", cmds, ins, Q.qkv_task(cmds, ins, pd),
                {"rows": base.expect["rows"][:1], "n_tail0": n_tail})


def cases(pd: dict) -> list[Case]:
    base = trace(pd)
    out = [base] + errors(pd, base)
    if Q.params(pd).HEAD_DIM == 64:            # the unit's D: the sparse call (toy-D)
        pg = trace_paged(pd)
        out += [pg, paged_far(pd, pg)]
    return out


__all__ = ["Case", "cases", "errors", "paged_far", "trace", "trace_paged"]
