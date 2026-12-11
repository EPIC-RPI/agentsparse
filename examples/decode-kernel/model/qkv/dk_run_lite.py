"""The kernel emulator at toy-B or toy-D (the pinned copy, ``model/kernel``) and its decode,
recording what ``d_qkv`` is given and what the emulator's quantisers produce."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "kernel"
if str(ROOT / "model") not in sys.path:
    sys.path.insert(0, str(ROOT / "model"))
import dk_emu as E  # noqa: E402
import dk_fp as F  # noqa: E402

MANIFEST = {"toy-B": "system_toyB.toml", "toy-D": "system_toyD.toml",
            "toy-D-sparse": "system_toyD_sparse.toml"}


def emulator(name: str):
    """The emulator of a vendored manifest: ``DkEmulator`` for toy-B and toy-D, the sparse
    call's ``DkEmulatorSparse`` (the attention unit's arithmetic, 1,610 prompt tokens,
    B70) for ``toy-D-sparse``."""
    from agentsparse.bridge.system import manifest as mf

    m = mf.load(ROOT / MANIFEST[name])
    cls = E.DkEmulatorSparse if name == "toy-D-sparse" else E.DkEmulator
    return cls(m), m


def kernel_prompt(seed: int, vocab: int, n: int) -> list[int]:
    """The kernel study's seeded prompt (`decode-kernel` ``dk_run.prompt_tokens``,
    the prompts of ``dk_make_runs.py toyd-sparse``)."""
    return [int(t) for t in np.random.default_rng([seed, 0x5052]).integers(0, vocab, size=n)]


def prompt(seed: int, vocab: int, n: int) -> list[int]:
    return [int(t) for t in np.random.default_rng([seed, 0x51]).integers(0, vocab, n)]


def decode(emu, m, toks: list[int], n_steps: int, *, state: dict | None = None):
    """Teacher-forced over ``toks``, then ``n_steps`` free-running steps. Returns the K/V
    history per layer and, per (position, layer), the rotated rows ``y`` (S16 order: per
    KV head its query heads, k, v), the emulator's codes and ``(kappa_q, kf)``. With
    ``state`` (a prompt state of ``emu.prefill(toks)``) the prompt is not run again: the
    history starts from it and only the ``n_steps`` decode steps are recorded."""
    L, KV, GQ, HD = emu.cfg.L, emu.KV, emu.GQ, emu.HD
    names = ("k_new", "v_new", "sv_new")
    quant = {"k_new": "k_quant", "v_new": "v_quant", "sv_new": "sv_quant"}
    hist = [{n: np.zeros((0, *m.shape_of(m.probe(n))), dtype=m.probe(n).dtype) for n in names}
            for _ in range(L)]
    if state is not None:
        hist = [{n: np.asarray(state[f"history.{n}"][ly]) for n in names} for ly in range(L)]
    got: dict = {}
    oq, ok, ov = emu.q_quant, emu.k_quant, emu.v_quant

    def q_quant(q, layer):
        r = oq(q, layer)
        got["q"], got["kappa"] = np.array(q), np.array(r[1])
        return r

    def k_quant(k, layer):
        got["k"] = np.array(k)
        return ok(k, layer)

    def v_quant(v, layer):
        got["v"] = np.array(v)
        return ov(v, layer)

    emu.q_quant, emu.k_quant, emu.v_quant = q_quant, k_quant, v_quant
    rec = {}
    seq = list(toks)
    pos = 0
    if state is not None:
        pos = int(state["position"])
        seq.append(int(state["token"]))
    while pos < len(toks) + n_steps:
        h = emu.run_embed(int(seq[pos]))
        for ly in range(L):
            o = emu.run_layer(ly, h, hist[ly], pos)
            for n in names:
                hist[ly][n] = np.concatenate([hist[ly][n],
                                              o.taps[quant[n]].codes[None].astype(hist[ly][n].dtype)])
            y = np.concatenate([np.concatenate([got["q"][j].reshape(-1), got["k"][j], got["v"][j]])
                                for j in range(KV)]).astype(np.float32)
            kk = [F.kappa_fixed(np.float32(x)) for x in got["kappa"]]
            rec[(pos, ly)] = {"y": y, "kc": o.taps["k_quant"].codes.astype(np.int64),
                              "vc": o.taps["v_quant"].codes.astype(np.int64),
                              "sv": o.taps["sv_quant"].codes.astype(np.int64),
                              "qc": o.taps["q_quant"].codes.astype(np.int64), "kappa": kk}
            h = o.value
        tok = emu.pick(emu.run_head(h).value)
        if pos + 1 >= len(seq):
            seq.append(tok)
        pos += 1
    return hist, rec
