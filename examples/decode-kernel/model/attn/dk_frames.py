"""Frames of the attention unit built from the decode kernel's own emulator (study
dk-attn, a later step; decode-kernel contract 3.5 "Frames", 6.2 rung 2).

The emulator is decode-kernel's ``dk_emu`` at ``toy-D`` (HEAD_DIM 64, 8 query heads over 2
KV heads: ``G_Q = 4``, the unit's D = 64 frame), vendored under ``kernel/`` and pinned in
``study.toml [[depends]]`` (commit 09010c7). Nothing here computes attention: the
emulator's ``attend`` (its own dense definition, contract PROPOSED P5) is recorded where it
is called, and the unit's golden ``attend_frame`` (``model/op_spa.py::golden``) is run on
frames made of the emulator's own codes:

- :func:`emulator_frames`: the emulator's prefill of a seeded prompt (every position is a
  decode row of every layer): per (position, layer, KV head) the query codes and ``kappa``
  that ``q_quant`` produced and the K/V history ``[sv, k, v]`` that ``attend`` was given
  (the current token included, C7);
- :func:`layer0_history`: the history of layer 0 alone at long context (4k, 16k tokens),
  with ``attend`` replaced by a stub, which layer 0's keys, values and queries do not
  depend on; the rotary table is the emulator's formula extended past toy-D's
  ``MAX_POS`` = 4,096 (``make_tensors`` on a copy of the configuration; every other
  tensor is the same draw);
- images: :func:`image_tail` (every token in the raw tail: what the kernel's packer writes
  today, ``dk_pack.pack_kv``), laid out by the unit's ``write_kv_image``;
  :func:`kernel_tail_bytes` the same image with the kernel's own tail bytes
  (``dk_kv.pack_tail``; with ``signmag`` the pre-K1 sign-magnitude values, the negative
  control nc-signmag-tail); :func:`image_paged` (the prompt in pages before a boundary,
  the sink page first, as contract 3.5 describes for long prompts). The host's
  clustering is not the kernel's to define (N61 open question 5): pages here are
  positional (16 consecutive tokens), centroids the int8 mean of a page's keys under one
  scale per head (the rule of the injector's ``centroid_int8``);
- :func:`budget_tiers`: the flagship policy's tier counts of one decode row (the injector's
  ``scaled_page._fit_budget`` at D = 64, budget 16 Quest pages, rewritten here without
  torch);
- :func:`tag`: a descriptor with the K/V port in address bits 30:28 (contract C10).
"""

from __future__ import annotations

import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from spa_ref import core, frame

sf = frame
KERNEL = Path(__file__).resolve().parents[1] / "kernel"
TAG_LSB = 28  # contract C10: the K/V port in address bits 30:28
BASES = ("cent_base", "hdr_base", "key_base", "val_base", "sink_base", "tail_base")


def _kernel_path() -> None:
    p = str(KERNEL / "model")
    if p not in sys.path:
        sys.path.insert(0, p)


def emulator(tensors: dict | None = None) -> Any:
    """decode-kernel's ``DkEmulator`` on its toy-D manifest (the vendored, pinned copy)."""
    _kernel_path()
    from agentsparse.bridge.system import manifest as mf
    from agentsparse.bridge.system.emulator import load_class

    m = mf.load(KERNEL / "system_toyD.toml")
    cls, _, _ = load_class(m.emulator, m.root)
    return cls(m, tensors=tensors) if tensors is not None else cls(m)


def prompt(seed: int, n: int, vocab: int = 512) -> list[int]:
    rng = np.random.default_rng([seed, 0x4B32])
    return [int(t) for t in rng.integers(0, vocab, size=n)]


@dataclass
class Rec:
    """One decode row of one layer and KV head, as the emulator's ``attend`` saw it."""

    pos: int
    layer: int
    head: int
    q: np.ndarray  # (G_Q, HD) int64 query codes
    kappa: np.float32
    hist: np.ndarray  # (pos + 1, 1 + 2 HD) int64: [sv, k[0..HD), v[0..HD)]
    acc_p5: np.ndarray  # the emulator's own attend (P5), for the comparison only
    den_p5: np.ndarray


def _words(hist: dict, j: int) -> np.ndarray:
    return np.concatenate([hist["sv_new"][:, j, None].astype(np.int64),
                           hist["k_new"][:, j].astype(np.int64),
                           hist["v_new"][:, j].astype(np.int64)], axis=1)


def emulator_frames(seed: int, n_tokens: int) -> list[Rec]:
    """The emulator's prefill of ``prompt(seed, n_tokens)``, every ``attend`` recorded."""
    emu = emulator()
    out: list[Rec] = []
    orig = emu.attend
    calls = [0]

    def rec(qc, kappa, hist):  # called once per (position, layer), layers in order
        acc, den = orig(qc, kappa, hist)
        n, ly = hist["k_new"].shape[0], calls[0] % emu.cfg.L
        calls[0] += 1
        for j in range(np.asarray(qc).shape[0]):
            out.append(Rec(n - 1, ly, j,
                           np.asarray(qc[j], dtype=np.int64), np.float32(kappa[j]),
                           _words(hist, j), np.array(acc[j]), np.array(den[j])))
        return acc, den

    emu.attend = rec
    emu.prefill(prompt(seed, n_tokens))
    return out


def layer0_history(seed: int, n_tokens: int, rows: list[int]
                   ) -> tuple[np.ndarray, dict[int, list[tuple[np.ndarray, np.float32]]]]:
    """Layer 0 at ``n_tokens``: the history ``(n, N_KV, 1 + 2 HD)`` and, per row in
    ``rows``, per KV head ``(q codes (G_Q, HD), kappa)``."""
    _kernel_path()
    import dk_config as C
    import dk_emu as E

    base = C.get("toy-D")
    cfg = dataclasses.replace(base, p={**base.p, "MAX_POS": max(n_tokens, base.MAX_POS)})
    emu = emulator(tensors=E.make_tensors(cfg))
    want = set(rows)
    got: dict[int, list[tuple[np.ndarray, np.float32]]] = {}
    cur = {"pos": -1}

    def stub(qc, kappa, hist):  # layer 0's q, k, v do not depend on its attention output
        if cur["pos"] in want:
            got[cur["pos"]] = [(np.asarray(qc[j], dtype=np.int64), np.float32(kappa[j]))
                               for j in range(qc.shape[0])]
        kv, g, hd = qc.shape
        return np.zeros((kv, g, hd), dtype=np.int64), np.ones((kv, g), dtype=np.int64)

    emu.attend = stub
    m = emu.manifest
    hps = m.histories()
    empty = {p.name: np.zeros((0, *m.shape_of(p)), dtype=p.dtype) for p in hps}
    cols = {p.name: [] for p in hps}
    for pos, t in enumerate(prompt(seed, n_tokens)):
        cur["pos"] = pos
        h = emu.run_embed(int(t))
        o = emu.run_layer(0, h, empty, pos)
        for p in hps:
            cols[p.name].append(o.taps[p.quantiser].codes.astype(np.int64))
    hist = {k: np.stack(v) for k, v in cols.items()}
    words = np.stack([_words(hist, j) for j in range(emu.cfg.N_KV)], axis=1)
    return words, got


def image_tail(words: np.ndarray, *, prm: Any = None) -> Any:
    """Every token of ``words`` ``(n, 1 + 2 HD)`` in the raw tail, no pages, no sink (the
    kernel's packer today), as the unit's ``write_kv_image`` lays it out."""
    prm = prm or sf.FrameParams(t=16, d=64)
    hd = prm.d
    sv, k, v = words[:, 0], words[:, 1:1 + hd], words[:, 1 + hd:]
    return sf.write_kv_image(k, v, sv, np.zeros((0, prm.t)), np.zeros((0, hd)), boundary=0,
                             sink=False, levels=True, repr="signmag", params=prm)


def kernel_tail_bytes(img: Any, words: np.ndarray, *, signmag: bool = False) -> bytes:
    """``img``'s bytes with its tail replaced by the kernel's own: ``dk_kv.pack_tail`` of
    ``words`` (contract 3.5, ``kv_app``'s appends). ``signmag``: the tail's values as the
    kernel wrote them before K1 (``dk_kv.sm_byte``, the planted fault of the negative
    control nc-signmag-tail)."""
    _kernel_path()
    import dk_kv

    prm = img.params
    w = np.asarray(words, dtype=np.int64)
    tail = bytearray(dk_kv.pack_tail(w, prm.t, prm.d, len(w)))
    if signmag:
        page = 2 * prm.t + 2 * prm.t * prm.d
        for t in range(len(w)):
            p, slot = divmod(t, prm.t)
            v0 = p * page + 2 * prm.t + prm.t * prm.d + prm.d * slot
            tail[v0:v0 + prm.d] = dk_kv.sm_byte(w[t, 1 + prm.d:]).tobytes()
    data = bytearray(img.data)
    data[img.tail_base:img.tail_base + len(tail)] = tail
    return bytes(data)


def centroids(k: np.ndarray, pages: np.ndarray) -> np.ndarray:
    """int8 centroids of ``pages`` (token indices ``(P, T)``): the mean of each page's
    int8 keys, one symmetric scale for the head (``absmax / 127``, round half to even),
    as the injector's ``centroid_int8`` with the key scales folded (keys already codes)."""
    x = k[pages].astype(np.float64).mean(axis=1)
    amax = float(np.abs(x).max()) if x.size else 0.0
    scale = amax / core.QMAX if amax > 0 else 1.0
    return np.clip(np.round(x / scale), -core.QMAX, core.QMAX).astype(np.int64)


def image_paged(words: np.ndarray, boundary: int, *, levels: bool = True,
                prm: Any = None) -> Any:
    """Tokens before ``boundary`` (a multiple of T, at least T) in positional pages, page 0
    the sink, the rest in the raw tail (contract 3.5's image of a long prompt)."""
    prm = prm or sf.FrameParams(t=16, d=64)
    t, hd = prm.t, prm.d
    if boundary % t or boundary < t:
        raise ValueError("boundary: a positive multiple of T")
    sv, k, v = words[:, 0], words[:, 1:1 + hd], words[:, 1 + hd:]
    pages = np.arange(boundary).reshape(-1, t)
    return sf.write_kv_image(k, v, sv, pages, centroids(k, pages), boundary=boundary,
                             sink=True, levels=levels, repr="signmag", params=prm)


ALLOCS = {"u4lv": ((4, 65536),), "t84lv16": ((8, 3), (4, 65536)), "u8": ((8, 65536),)}


def budget_tiers(pos: int, boundary: int, alloc: str, budget: int = 16, t: int = 16,
                 d: int = 64) -> tuple[tuple[int, int, int], ...]:
    """The tier table of the decode row at ``pos`` under the flagship policy (the
    injector's ``scaled_page_attention._fit_budget`` with ``budget`` pages, clustered pages
    with int8 centroids, the sink page, the 8-bit tail from ``boundary``; ``u4lv`` and
    ``t84lv16`` with page-local key levels): the total bytes of the Quest 8-bit read of
    ``budget`` pages at ``pos``, less the always-read sink and tail pages, filled tier by
    tier after paying ``d`` centroid bytes per candidate when ranking is needed."""
    page8 = core.page_bytes(t, d, 8)
    full = pos // t
    skq = 1 if full >= 1 else 0
    ncq = full - skq
    bq = (2 * d * ncq + (budget + 1 + skq) * page8 if ncq > budget
          else (ncq + 1 + skq) * page8)
    n_dense = -(-(pos + 1 - boundary) // t)
    room = bq - (n_dense + 1) * page8
    lv = 2 * d if alloc != "u8" else 0
    tiers = ALLOCS[alloc]
    costs = [core.page_bytes(t, d, b) + lv for b, _ in tiers]
    nc = boundary // t - 1  # every clustered page but the sink

    def fit(avail: float) -> list[int]:
        out, left = [], avail
        for (_, cnt), c in zip(tiers, costs, strict=True):
            kk = max(0, min(int(cnt), int(left // c))) if left > 0 else 0
            out.append(kk)
            left -= kk * c
        return out

    free = fit(room)
    counts = free if nc <= free[0] else fit(room - d * nc)
    return tuple((b, b, n) for (b, _), n in zip(tiers, counts, strict=True))


def frame_row(img: Any, pos: int, tiers: Any, q: np.ndarray, kappa: np.float32,
              *, dense: bool = False) -> tuple[Any, bytes]:
    """The descriptor and the stream bytes of the frame of row ``pos`` (``d_qkv``'s frame,
    contract 3.5: the template's fields, ``kappa_q``, ``kf`` from the emulator's
    ``kappa`` by ``dk_fp.kappa_fixed``, ``g = G_Q``)."""
    _kernel_path()
    import dk_fp

    kq, kf = dk_fp.kappa_fixed(kappa)
    desc = img.descriptor(pos, tiers, kq, kf, q.shape[0], dense=dense)
    return desc, sf.pack_frame(desc, q)


def tag(desc: Any, port: int) -> Any:
    """``desc`` with every region base carrying ``port`` in bits 30:28 (contract C10)."""
    return dataclasses.replace(desc, **{b: getattr(desc, b) | (port << TAG_LSB)
                                        for b in BASES})


def kernel_unit_calls(seed: int, n_tokens: int) -> tuple[list[dict], dict]:
    """Frames exactly as the decode kernel builds them, with the kernel's own reference
    answer. decode-kernel's ``DkEmulatorUnit`` (manifest ``system_toyD_unit.toml``: the
    emulator with the attention unit's arithmetic and its refusal domain) runs the prefill
    of ``prompt(seed, n_tokens)``. The K/V port buffers are the kernel packer's own
    (``dk_pack.kv_ports`` of the prompt's history, capacity ``n_tokens``: layer ``l``'s
    raw-tail image at ``l * KV_IMG_STRIDE`` of port ``j``). Each ``attend`` call gives,
    per KV head ``j``, the frame ``d_qkv`` sends: the packer's descriptor template
    ``dk_pack.kv_desc`` on those buffers (absolute bases with the port tag in bits 30:28,
    every token in the raw tail, the dense flag) with the step's ``n_tail``, ``kappa_q``,
    ``kf`` and ``g = G_Q``, packed as the emulator packs them, then the queries. The
    expected output is the emulator's own ``(acc, den)`` (``out_words``). A row reads only
    its first ``n_tail`` tokens and the tail is append-only, so the buffers of the whole
    prompt serve every row. Returns the frames (``row``, ``want``, ``layer``, ``head``,
    ``pos``) and ``{j: port buffer}``."""
    _kernel_path()
    import struct

    import dk_fp
    import dk_pack
    from agentsparse.bridge.system import manifest as mf
    from agentsparse.bridge.system.emulator import load_class

    m = mf.load(KERNEL / "system_toyD_unit.toml")
    cls, _, _ = load_class(m.emulator, m.root)
    emu = cls(m)
    cfg = emu.cfg
    prm = sf.FrameParams(t=cfg.T, d=cfg.HEAD_DIM)
    stride = dk_pack.kv_img_stride(cfg, n_tokens)
    orig = emu.attend
    frames: list[dict] = []
    hist_of: dict[tuple[int, int], np.ndarray] = {}

    def rec(qc, kappa, hist):
        acc, den = orig(qc, kappa, hist)
        ly = emu._layer or 0
        n = len(hist["k_new"])
        for j in range(qc.shape[0]):
            tpl = bytearray(dk_pack.kv_desc(cfg, ly, j, n - 1, stride))
            kq, kf = dk_fp.kappa_fixed(kappa[j])
            struct.pack_into("<HbB", tpl, 30, kq, kf, cfg.G_Q)
            q = np.asarray(qc[j], dtype=np.int64)
            row = bytes(tpl) + (q & 0xFF).astype(np.uint8).tobytes()
            frames.append({"row": row, "want": sf.out_words(acc[j], den[j], prm),
                           "layer": ly, "head": j, "pos": n - 1})
            hist_of[(ly, j)] = _words(hist, j)
        return acc, den

    emu.attend = rec
    emu.prefill(prompt(seed, n_tokens))
    history = np.stack([np.stack([hist_of[(ly, j)] for j in range(cfg.N_KV)], axis=1)
                        for ly in range(cfg.L)])            # [L, n, N_KV, 1 + 2 HD]
    bufs, _ = dk_pack.kv_ports(history, cfg, n_tokens)
    return frames, {j: bufs[f"kv_{j}"] for j in range(cfg.N_KV)}

__all__ = ["ALLOCS", "Rec", "budget_tiers", "centroids", "emulator", "emulator_frames",
           "frame_row", "image_paged", "image_tail", "kernel_tail_bytes", "kernel_unit_calls", "layer0_history", "prompt", "tag"]
