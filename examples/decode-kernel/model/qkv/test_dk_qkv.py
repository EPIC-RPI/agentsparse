"""d_qkv's golden against the kernel's own results and the kernel's frame model.

- On the emulator's decode at toy-B and toy-D, the golden's S17 and S22 words carry the
  emulator's codes (k, v, sv, q) and ``(kappa_q, kf)`` (the acceptance test of
  `dk-seq`'s replay stand-in), the frames are the unit's ``pack_frame`` of the
  template with the step's fields, and the appends equal ``dk_kv.append_bursts``'s.
- Every case's frame counts match ``dk_graph.plan`` for ``d_qkv`` (the kernel's definition of
  the error path), and its statuses the declared ones.
"""

from __future__ import annotations

import dataclasses
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dk_cases as DC  # noqa: E402
import dk_qkv as Q  # noqa: E402

import dk_graph as G  # noqa: E402  (model/kernel/model, via dk_qkv)
import dk_kv as K  # noqa: E402

TOY = {"toy-B": {"W_E": 16, "HEAD_DIM": 16, "G_Q": 2, "N_KV": 2, "N_ENG": 1, "PAGE_T": 16, "L_MAX": 2},
       "toy-D": {"W_E": 16, "HEAD_DIM": 64, "G_Q": 4, "N_KV": 2, "N_ENG": 2, "PAGE_T": 16, "L_MAX": 2}}


@pytest.fixture(scope="module", params=list(TOY))
def point(request):
    pd = dict(TOY[request.param])
    return request.param, pd, DC.cases(pd)


def _status(run):
    return [(d >> 72) & 0xFF for d in run.done]


def _traces(cs):
    """The decode traces of a point: the tail-only ``trace`` and (toy-D) the sparse call's
    ``paged``."""
    return [c for c in cs if c.name in ("trace", "paged")]


def test_trace_carries_the_emulators_codes(point):
    name, pd, cs = point
    p = Q.params(pd)
    for tr in _traces(cs):
        _carries_codes(tr, p)


def _carries_codes(tr, p):
    assert all(s == 0 for s in _status(tr.run))
    toks = {j: list(tr.run.outputs[f"kv_tok{j}"]) for j in range(p.N_KV)}
    frames = {e: list(tr.run.outputs[f"frame{e}"]) for e in range(p.E)}
    for row in tr.expect["rows"]:
        for j in range(p.N_KV):
            w = [toks[j].pop(0) for _ in range(p.tok_words)]
            assert (w[0] >> 40) & 0xFFFF == row["sv"][j]
            kb = Q.bytes_of(w[1:1 + p.code_words])[:p.HEAD_DIM]
            vb = Q.bytes_of(w[1 + p.code_words:1 + 2 * p.code_words])[:p.HEAD_DIM]
            assert list(np.frombuffer(kb, np.int8)) == list(row["kc"][j])
            assert list(np.frombuffer(vb, np.int8)) == list(row["vc"][j])
        for j in range(p.N_KV):
            fw = [frames[j % p.E].pop(0) for _ in range(2 + p.q_beats)]
            raw = Q.bytes_of(fw)
            kq, kf = struct.unpack_from("<Hb", raw, 30)
            assert (kq, kf) == tuple(row["kappa"][j])
            qc = np.frombuffer(raw[64:64 + p.G_Q * p.HEAD_DIM], np.int8)
            assert list(qc) == list(row["qc"][j].reshape(-1))
            assert struct.unpack_from("<H", raw, 28)[0] == tr.expect["n_tail0"] + row["step"]


def test_appends_equal_the_kernels_appender(point):
    """S17's address, slot and held beat are the kernel appender's for the token
    (``dk_kv.append_bursts`` at HEAD_DIM 64, its ``held_after`` at 16, which
    ``append_bursts`` refuses): the held beat starts from the kvtab seed at step 0."""
    name, pd, cs = point
    p = Q.params(pd)
    for tr in _traces(cs):
        _appends_equal(tr, p)


def _appends_equal(tr, p):
    toks = {j: list(tr.run.outputs[f"kv_tok{j}"]) for j in range(p.N_KV)}
    kvt = tr.inputs["kvtab_rd"]
    held = {}
    for n, row in enumerate(tr.expect["rows"]):
        raw = Q.bytes_of(kvt[n * p.kvt_words:(n + 1) * p.kvt_words])
        for j in range(p.N_KV):
            ent = Q.entry_of(raw[j * p.stride:(j + 1) * p.stride], p.HEAD_DIM)
            w = [toks[j].pop(0) for _ in range(p.tok_words)]
            t = struct.unpack_from("<H", ent.desc, Q.D_N_TAIL)[0] - 1 + row["step"]
            base = struct.unpack_from("<I", ent.desc, Q.D_TAIL_BASE)[0] & Q.PORT_MASK
            key = (row["layer"], j)
            prev = ent.seed if row["step"] == 0 else held[key]
            sv = int(row["sv"][j])
            beat = (w[-1] & ((1 << 256) - 1)).to_bytes(32, "little")
            assert beat == K.held_after(prev, t % p.T, sv)
            assert (w[0] >> 32) & 0xFF == t % p.T
            assert w[0] & 0xFFFFFFFF == base + (t // p.T) * p.raw_page
            if p.HEAD_DIM % 32 == 0:
                word = np.concatenate([[sv], row["kc"][j], row["vc"][j]])
                b = K.append_bursts(base, t, word, p.T, p.HEAD_DIM, prev)
                assert b[0][0] == w[0] & 0xFFFFFFFF and b[0][1] == beat
            held[key] = beat


def test_frames_follow_the_kernels_plan(point):
    """Every case writes the frames ``dk_graph.plan`` names for d_qkv's commands (one frame
    per output step, a stub one word long), whatever its status."""
    name, pd, cs = point
    p = Q.params(pd)
    g = G.Graph(L=2, N_KV=p.N_KV, P=2, E=p.E, HAD=True, n_steps=1)
    for c in cs:
        want = {s: 0 for s in Q.out_names(p)}
        for w in c.cmds:
            f = Q.cmd_fields(w)
            if f["opcode"] == Q.OP_END:
                break
            if f["opcode"] not in (Q.OP_BUILD, Q.OP_DRAIN):
                continue
            cmd = G.Cmd("d_qkv", 0, "DRAIN" if f["opcode"] == Q.OP_DRAIN else "BUILD", "ATTN",
                        f["step"], f["layer"], {"frames": f["arg1"]}, bool(f["flags"] & 1))
            for st in G.plan(g, cmd):
                if st[0] != "out":
                    continue
                s = {"S17": "kv_tok", "S22": "frame", "S28": "asig", "S31": "pr_q"}[st[1][:3]]
                s += st[1][4:] if "." in st[1] else ""
                want[s] += st[2]
        for s, n in want.items():
            words = c.run.outputs[s]
            last = 1 if s == "asig" else None
            frames = len(words) if s == "asig" else sum((w >> 256) & 1 for w in words)
            assert frames == n, (c.name, s, frames, n)


EXPECTED = {"void": 0, "refused": 7, "stub_in": 8, "short_qkv": 8, "short_kvt": 8,
            "ack_status": 0, "after_reset": 8, "drain": 0, "drain_rounds": 0, "unknown_op": 7, "nonfinite": 3,
            "probe": 0, "paged": 0, "paged_far": 0, "nonfinite_v": 3, "nonfinite_k": 3,
            "zero_heads": 0}


def test_zero_heads_give_zero_codes(point):
    """zero_heads: the first head's queries and the last head's values are all +-0: their
    codes are 0 (dk_emu: scale 1), the rest of the frame quantised as in the trace."""
    name, pd, cs = point
    p = Q.params(pd)
    c = next(x for x in cs if x.name == "zero_heads")
    assert _status(c.run)[0] == 0
    f0 = c.run.outputs["frame0"]
    qb = b"".join(w.to_bytes(33, "little")[:32] for w in f0[2:2 + p.q_beats])
    assert not any(qb[:p.G_Q * p.HEAD_DIM])                 # head 0's query codes


def test_error_statuses(point):
    name, pd, cs = point
    for c in cs[1:]:
        assert _status(c.run)[0] == EXPECTED[c.name], c.name
        assert (c.run.done[-1] >> 80) & 0xFF == 15          # END answers


def test_no_append_on_the_error_path(point):
    """No S17 frame that kv_app could write: on a nonzero status or a void BUILD every S17
    frame is a one-word stub (3.9 point 3)."""
    name, pd, cs = point
    p = Q.params(pd)
    for c in cs[1:]:
        if _status(c.run)[0] or c.name == "void":
            for j in range(p.N_KV):
                assert c.run.outputs[f"kv_tok{j}"] in ([], [Q.STUB_BEAT]), c.name


def test_ack_with_a_status_stubs_the_later_frames(point):
    name, pd, cs = point
    p = Q.params(pd)
    c = next(x for x in cs if x.name == "ack_status")
    assert _status(c.run)[0] == 0
    assert all(c.run.outputs[f"frame{e}"] == [Q.STUB_BEAT] * (p.N_KV // p.E) for e in range(p.E))
    assert c.run.outputs["asig"] == [Q.SV_STUB] * p.N_KV
    assert len(c.run.outputs["kv_tok0"]) == p.tok_words          # its append went out


def test_frame_is_the_units_pack_frame(point):
    """The descriptor beats are ``spa_frame.pack_frame`` of the template with the step's
    ``n_tail``, ``kappa_q``, ``kf`` and ``g``."""
    sf = DC._unit()
    name, pd, cs = point
    p = Q.params(pd)
    for tr in _traces(cs):
        _pack_frame_equal(tr, p, sf)


def _pack_frame_equal(tr, p, sf):
    raw0 = Q.bytes_of(tr.inputs["kvtab_rd"][:p.kvt_words])
    tpl = raw0[:64]
    fw = tr.run.outputs["frame0"][:2 + p.q_beats]
    raw = Q.bytes_of(fw)
    vals = {nm: struct.unpack_from("<" + code, tpl, off)[0] for nm, code, off in sf.DESC_FIELDS}
    tiers = tuple(struct.unpack_from("<BBH", tpl, sf.TIER_OFFSET + 4 * i)
                  for i in range(vals["n_tiers"]))
    fl = vals["flags"]
    desc = sf.FrameDesc(*(vals[k] for k in ("cent_base", "hdr_base", "key_base", "val_base",
                                              "sink_base", "tail_base", "page_first", "n_cand",
                                              "n_tail", "kappa_q", "kf", "g")), tiers,
                        dense=bool(fl & sf.F_DENSE), sink=bool(fl & sf.F_SINK),
                        levels=bool(fl & sf.F_LEVELS),
                        repr="signmag" if fl & sf.F_SIGNMAG else "twos")
    kq, kf = struct.unpack_from("<Hb", raw, 30)
    d2 = dataclasses.replace(desc, n_tail=desc.n_tail, kappa_q=kq, kf=kf, g=p.G_Q)
    qc = np.frombuffer(raw[64:64 + p.G_Q * p.HEAD_DIM], np.int8).reshape(p.G_Q, p.HEAD_DIM)
    assert sf.pack_frame(d2, qc.astype(np.int64)) == raw


@pytest.fixture(scope="module")
def toyd():
    """The toy-D point's cases (the sparse call is at the unit's D = 64 only)."""
    pd = dict(TOY["toy-D"])
    return Q.params(pd), {c.name: c for c in DC.cases(pd)}


def _paged(toyd):
    return toyd


def test_paged_templates_reach_the_frames(toyd):
    """On the sparse call's templates every frame carries the paged descriptor: six
    distinct bases with the port tag, ``tail_base mod 4,096 = 2,080``, ``page_first`` 1,
    ``n_cand`` 99, ``n_tail = N + 1 - boundary + s``, flags SINK, LEVELS, SIGNMAG, B70."""
    p, by = _paged(toyd)
    pg = by["paged"]
    frames = {e: list(pg.run.outputs[f"frame{e}"]) for e in range(p.E)}
    for row in pg.expect["rows"]:
        for j in range(p.N_KV):
            raw = Q.bytes_of([frames[j % p.E].pop(0) for _ in range(2 + p.q_beats)])
            b = struct.unpack_from("<6I", raw, 0)
            assert len(set(b)) == 6 and all(x >> 28 == j for x in b)
            assert (b[5] & Q.PORT_MASK) % 4096 == 2080
            pf, nc, nt = struct.unpack_from("<3H", raw, 24)
            assert (pf, nc, nt) == (1, 99, 1610 + 1 - 1600 + row["step"])
            assert raw[34] == 2 | 4 | 8 and raw[35] == 2
            assert struct.unpack_from("<BBHBBH", raw, 36) == (8, 8, 16, 4, 4, 54)


def test_paged_appends_and_frames_are_the_reference(toyd):
    """The paged call end to end below the unit: the port buffers of ``pack_kv_paged`` with
    d_qkv's S17 tokens applied by the kernel's appender equal ``write_kv_image`` of the
    whole history (the prompt's pages and centroids, the tail grown), and the unit's
    ``attend_frame`` on them with d_qkv's S22 frames (port tag cleared) equals
    ``attend_frame`` on that image with the unit's own descriptor of the row, which is the
    reference's answer (`decode-kernel` ``test_kernel_frames_equal_attend_frame``);
    70 of 99 pages read (B70); the tail crosses a raw page at step 6."""
    import dk_pack

    sf = DC._unit()
    p, by = _paged(toyd)
    pg = by["paged"]
    bufs = {j: bytearray(pg.expect["ports"][f"kv_{j}"]) for j in range(p.N_KV)}
    toks = {j: list(pg.run.outputs[f"kv_tok{j}"]) for j in range(p.N_KV)}
    frames = {e: list(pg.run.outputs[f"frame{e}"]) for e in range(p.E)}
    n, L = pg.expect["n_prompt"], len(pg.expect["hist"])
    stride = pg.expect["kv_bytes"] // L
    slots = set()
    prm = sf.FrameParams(t=p.T, d=p.HEAD_DIM)
    cfg = DC.kernel_config(p)
    for row in pg.expect["rows"]:
        ly, s = row["layer"], row["step"]
        h = pg.expect["hist"][ly]
        for j in range(p.N_KV):
            w = [toks[j].pop(0) for _ in range(p.tok_words)]
            pa, slot = w[0] & 0xFFFFFFFF, (w[0] >> 32) & 0xFF
            slots.add(slot)
            word = np.concatenate([[row["sv"][j]], row["kc"][j], row["vc"][j]])
            held = (w[-1] & ((1 << 256) - 1)).to_bytes(32, "little")
            prev = bytes(bufs[j][pa:pa + 32]) if slot else None
            bursts = K.append_bursts(pa, slot, word, p.T, p.HEAD_DIM, prev)
            assert bursts[0][1] == held
            K.write(bufs[j], bursts)
            raw = Q.bytes_of([frames[j % p.E].pop(0) for _ in range(2 + p.q_beats)])
            desc, q = sf.parse_frame(raw, p.HEAD_DIM)
            desc = dataclasses.replace(desc, **{b: getattr(desc, b) & Q.PORT_MASK for b in (
                "cent_base", "hdr_base", "key_base", "val_base", "sink_base", "tail_base")})
            r = sf.attend_frame(desc, q, bytes(bufs[j]), prm)
            wj = np.concatenate([h["sv_new"][:n + s + 1, j, None].astype(np.int64),
                                 h["k_new"][:n + s + 1, j].astype(np.int64),
                                 h["v_new"][:n + s + 1, j].astype(np.int64)], 1)
            pr = dk_pack.kv_image(wj[:n], cfg)
            full = sf.write_kv_image(wj[:, 1:1 + p.HEAD_DIM], wj[:, 1 + p.HEAD_DIM:], wj[:, 0],
                                     pr.pages, dk_pack.page_centroids(wj[:n, 1:1 + p.HEAD_DIM],
                                                                      pr.pages),
                                     boundary=pr.boundary, sink=True, params=prm)
            assert bytes(bufs[j][ly * stride:ly * stride + len(full.data)]) == full.data
            kq, kf = row["kappa"][j]
            want = sf.attend_frame(full.descriptor(n + s, desc.tiers, kq, kf, p.G_Q), q, full)
            assert np.array_equal(r.acc, want.acc) and np.array_equal(r.den, want.den)
            assert r.ranked and len(r.selected) == 70
    assert 0 in slots and 15 in slots                  # a raw page crossed


def test_paged_far_reaches_the_4k_cut(toyd):
    """``paged_far``: tail token 1,023 of the sink-on image (``tail_base mod 4,096 =
    2,080``): S17 names page 63 and slot 15, and the kernel's appender cuts that token's
    value write at the 4 KiB boundary (the split ``kv_app`` makes)."""
    p, by = _paged(toyd)
    c = by["paged_far"]
    assert _status(c.run)[0] == 0
    row = c.expect["rows"][0]
    raw = Q.bytes_of(c.inputs["kvtab_rd"][:p.kvt_words])
    for j in range(p.N_KV):
        ent = Q.entry_of(raw[j * p.stride:(j + 1) * p.stride], p.HEAD_DIM)
        base = struct.unpack_from("<I", ent.desc, Q.D_TAIL_BASE)[0] & Q.PORT_MASK
        w = c.run.outputs[f"kv_tok{j}"][:p.tok_words]
        pa, slot = w[0] & 0xFFFFFFFF, (w[0] >> 32) & 0xFF
        assert (pa, slot) == (base + 63 * p.raw_page, 15)
        word = np.concatenate([[row["sv"][j]], row["kc"][j], row["vc"][j]])
        bursts = K.append_bursts(base, 1023, word, p.T, p.HEAD_DIM,
                                 (w[-1] & ((1 << 256) - 1)).to_bytes(32, "little"))
        assert len(bursts) == 4 and bursts[0][0] == pa
        assert any(a % 4096 == 0 for a, _, _ in bursts)
