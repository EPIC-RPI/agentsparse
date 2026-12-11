"""Harness frames from the decode-kernel study's own emulator (contract 8, a review).

For a configuration (``toyB`` / ``toyD``) the kernel emulator is built from its own
manifest with its own seeded tensors; its packer writes the port images; one prefill
token runs through the emulator's forward pass while every linear op's operand vector
and every activation quantiser's zero point ``z`` are captured. A frame is then:

- the activation frame (S8, the kernel's ``xq_words``) of the codes and zero point the
  emulator fed to one matrix of one layer;
- port ``port``'s stripe of that matrix: the bytes of the kernel's ``dk_pack.pack`` image,
  unchanged (its headers carry d_in, U10, since the vendored commit);
- the run's configuration: the port, ``P``, the matrix's layer (``L`` for the head) and
  the stripe's row count.

The kernel study must be beside this one (``../decode-kernel``) or named by
``LIN4_KERNEL_STUDY``; otherwise a point that asks for it fails with that message. Its
files are read at the commit the vendored golden records (``dk_vendor.SOURCE_COMMIT``),
exported once with ``git archive`` into this study's build directory, never from its
working tree: the kernel study may be under edit by its own builder.
"""

from __future__ import annotations

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
import l4  # noqa: E402

MANIFESTS = {"toyB": "system_toyB.toml", "toyD": "system_toyD.toml"}
LIN_OPS = {"qkv_proj": "qkv", "o_proj": "o", "gu_proj": "gu", "down_proj": "down",
           "lm_head": "head"}


def kernel_root() -> Path | None:
    env = os.environ.get("LIN4_KERNEL_STUDY", "").strip()
    root = Path(env) if env else MODEL.parents[1] / "decode-kernel"
    return root if (root / "model" / "dk_emu.py").is_file() else None


def pinned_root() -> Path:
    """The kernel study's files at ``SOURCE_COMMIT`` (exported once, read-only use)."""
    from agentsparse import study

    import dk_vendor

    root = kernel_root()
    if root is None:
        raise FileNotFoundError("the kernel study decode-kernel is not beside this "
                                "study (set LIN4_KERNEL_STUDY)")
    dest = study.build_root(MODEL.parent) / f"kernel-{dk_vendor.SOURCE_COMMIT[:12]}"
    if not (dest / "model" / "dk_emu.py").is_file():
        dest.mkdir(parents=True, exist_ok=True)
        tar = subprocess.run(["git", "-C", str(root), "archive", dk_vendor.SOURCE_COMMIT,
                              "model", "hw/layout", "study.toml", *MANIFESTS.values()],
                             capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
    return dest


def modules():
    root = pinned_root()
    if str(root / "model") not in sys.path:
        sys.path.insert(0, str(root / "model"))
    import dk_emu
    import dk_pack
    import dk_run
    return dk_emu, dk_pack, dk_run


def capture(emu, tokens) -> list[tuple[str, int, np.ndarray, int]]:
    """``(matrix, layer, operand vector, z)`` of every linear op of the emulator's forward
    pass over ``tokens``: the codes ``c`` and zero point ``z`` the op received (its operand
    is ``c - z``)."""
    ops: list[tuple[str, int, np.ndarray, int]] = []
    orig_call = emu._call_op

    def spy_call(decl, fn, args, kw):
        if decl.name in LIN_OPS:
            c, z = np.asarray(args[0], np.int64), int(args[1])
            layer = args[3] if len(args) > 3 else kw.get("layer", emu.cfg.L)
            ops.append((LIN_OPS[decl.name], int(layer), c - z, z))
        return orig_call(decl, fn, args, kw)

    emu._call_op = spy_call
    try:
        emu.prefill(tokens)
    finally:
        del emu._call_op
    return ops


@lru_cache(maxsize=2)
def load(config: str) -> dict[str, Any]:
    """The emulator, its packed images and index, and the first token's captures."""
    _, dk_pack, dk_run = modules()
    emu = dk_run.emulator(dk_run.manifest(MANIFESTS[config]))
    images, index = dk_pack.pack(emu.t, emu.cfg)
    tokens = dk_run.prompt_tokens(1, emu.cfg.VOCAB)[:1]
    caps = {}
    for m, ly, xd, z in capture(emu, tokens):
        caps.setdefault((m, ly), (xd, z))
    return {"emu": emu, "images": images, "index": index, "caps": caps}


def dims(cfg, name: str) -> tuple[int, int]:
    """(rows, d_in) of a matrix of the kernel configuration."""
    if name == "head":
        return cfg.VOCAB, cfg.D_MODEL
    _, rows, d_in, _ = next(x for x in cfg.matrices() if x[0] == name)
    return rows, d_in


def frame(point: dict[str, Any]) -> tuple[list[int], list[int], l4.RunCfg]:
    """``(activation words, weight words, run configuration)`` of a kernel point."""
    k = load(point["kernel"])
    emu, cfg = k["emu"], k["emu"].cfg
    name, port = point["matrix"], int(point["port"])
    layer = cfg.L if name == "head" else int(point["layer"])
    rows, d_in = dims(cfg, name)
    xd, z = k["caps"][(name, layer)]
    nports = cfg.P
    stripe = cfg.padded(rows) // nports
    port_k, off = k["index"][(name, layer, port)]
    assert port_k == port
    rb = cfg.row_beats(d_in, name == "head") * l4.WORD_BYTES
    image = k["images"][f"w_port{port}"]
    data = image[off:off + stripe * rb]
    codes = xd + z
    assert codes.min() >= 0 and codes.max() <= (1 << emu.bits) - 1
    xw = l4.xq_words(codes, z, site=l4.V.C.MATRIX[name], a4=emu.bits == 4)
    return xw, l4.words_of(data), l4.RunCfg(port=port, nports=nports, layer=layer,
                                            rows=stripe)


@lru_cache(maxsize=4)
def _packed(config: str, nports: int | None):
    """The kernel's port images and index for ``config``, packed for ``nports`` ports
    (None: the configuration's own ``P``), by the kernel's own ``dk_pack.pack``."""
    _, dk_pack, _ = modules()
    k = load(config)
    emu = k["emu"]
    if nports is None or nports == emu.cfg.P:
        return emu.cfg, k["images"], k["index"]
    cfg = type(emu.cfg)(f"{emu.cfg.name}-P{nports}", {**emu.cfg.p, "P": nports})
    images, index = dk_pack.pack(emu.t, cfg)
    return cfg, images, index


def engine_run(config: str, name: str, layer: int, nports: int | None = None
               ) -> dict[str, Any]:
    """One RUN of the whole engine on the kernel emulator's own tensors: the activation
    frame the emulator fed matrix ``name`` of ``layer`` (the head: ``L``), every port's
    weight frame of the kernel's image packed for ``nports`` ports, the rows a port carries,
    and the emulator's own accumulation of every real row (``want``)."""
    k = load(config)
    emu = k["emu"]
    cfg, images, index = _packed(config, nports)
    ly = emu.cfg.L if name == "head" else layer
    rows, d_in = dims(emu.cfg, name)
    xd, z = k["caps"][(name, ly)]
    if name == "head":
        want = emu.t["m_head"].astype(np.int64) * (emu.w_head @ xd)
    else:
        want = emu.wm[f"{name}{ly}"] @ xd
    stripe = cfg.padded(rows) // cfg.P
    rb = cfg.row_beats(d_in, name == "head") * l4.WORD_BYTES
    ports = []
    for port in range(cfg.P):
        port_k, off = index[(name, ly, port)]
        assert port_k == port
        ports.append(l4.words_of(images[f"w_port{port}"][off:off + stripe * rb]))
    xw = l4.xq_words(xd + z, z, site=l4.V.C.MATRIX[name], a4=emu.bits == 4)
    return {"xw": xw, "ports": ports, "layer": ly, "stripe": stripe, "rows": rows,
            "want": [int(v) for v in want], "P": cfg.P}
