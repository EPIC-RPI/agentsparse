"""The kernel's NumPy emulator at ``l1b`` on the exported tensors.

Since the kernel study's A2 revision (pinned `da113ec`) ``DkEmulator`` takes
``tensors=`` at ``l1b`` and applies the online Hadamard ``had`` itself (configuration
``HAD``), so this module no longer subclasses it: :func:`emulator` binds the export's
tensors to the pinned class unchanged. :func:`had_f32` is this study's first statement of
the op (recipe.md D1), kept as a second implementation; ``test_l1b.py`` checks it equals
the kernel's ``dk_emu.had``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KROOT = HERE.parent / "systems"
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import dk_emu as E  # noqa: E402
import dk_fp as F  # noqa: E402

f32 = np.float32
#: ExecuTorch normalize_after_fht for log2 n = 13, in binary32
HAD_INV = f32(1) / (f32(1 << 6) * f32(math.sqrt(2)))


def had_f32(x: np.ndarray) -> np.ndarray:
    """Normalised Walsh-Hadamard transform of the last axis (length 8,192): butterfly
    stages step 1, 2, ..., n/2, ``(a + b, a - b)`` each rounded and flushed, then
    ``* HAD_INV``."""
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[-1]
    if n != 8192:       # HAD_INV is the 8,192-point normalisation (the kernel's had_inv(n)
        raise ValueError("had_f32: length 8192 only; use dk_emu.had")  # covers any n)
    lead = x.shape[:-1]
    step = 1
    while step < n:
        y = x.reshape(*lead, n // (2 * step), 2, step)
        a, b = y[..., 0, :], y[..., 1, :]
        x = np.stack([F.ftz(a + b), F.ftz(a - b)], axis=-2).reshape(*lead, n)
        step *= 2
    return F.ftz(x * HAD_INV)


def manifest():
    from agentsparse.bridge.system import manifest as mf  # (lazy: a GPU host has no framework)

    return mf.load(KROOT / "system_l1b.toml")


def emulator(tensors: dict, scale_rule: str = "calibrated", unit: bool = False):
    """The pinned ``DkEmulator`` at ``l1b`` with the export's tensors. Since the kernel's
    A3 (97500f4) it refuses ``l1b`` tensors unless their attention scales are declared
    ``"calibrated"`` (contract 6.3: E6 of recipe.md, the export in ``export_cal/``)."""
    cls = E.DkEmulatorUnit if unit else E.DkEmulator     # unit: the attention unit's golden
    return cls(manifest(), tensors=tensors, scale_rule=scale_rule)


def load_tensors(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def run_steps(emu, tokens: list[int]) -> dict[str, np.ndarray]:
    """Teacher-forced steps of the NumPy emulator over ``tokens`` (the prefill loop of
    ``dk_emu._DkBase.prefill``), keeping every block input, every quantiser's codes and
    zero point per (position, layer), the head's codes and the logits."""
    m = emu.manifest
    names = ("k_new", "v_new", "sv_new")
    quant = {"k_new": "k_quant", "v_new": "v_quant", "sv_new": "sv_quant"}
    hist = [{n: np.zeros((0, *m.shape_of(m.probe(n))), dtype=m.probe(n).dtype)
             for n in names} for _ in range(m.layers)]
    L = m.layers
    out: dict[str, list] = {"block_in": [], "logits": []}
    taps: dict[str, list] = {}
    for pos, tok in enumerate(tokens):
        h = emu.run_embed(int(tok))
        bi = [h]
        for ly in range(L):
            o = emu.run_layer(ly, h, hist[ly], pos)
            for n in names:
                hist[ly][n] = np.concatenate([hist[ly][n],
                                              o.taps[quant[n]].codes[None].astype(hist[ly][n].dtype)])
            for q, tp in o.taps.items():
                taps.setdefault(q, []).append(tp.codes)
                taps.setdefault(q + "_z", []).append(np.asarray(tp.z()).reshape(-1)[:1])
            h = o.value
            bi.append(h)
        hd = emu.run_head(h)
        taps.setdefault("head_in_quant", []).append(hd.taps["head_in_quant"].codes)
        taps.setdefault("head_in_quant_z", []).append(
            np.asarray(hd.taps["head_in_quant"].z()).reshape(-1)[:1])
        out["block_in"].append(np.stack(bi))
        out["logits"].append(hd.value)
    res = {k: np.stack(v) for k, v in out.items()}
    for q, v in taps.items():
        res["tap_" + q] = np.stack(v)
    return res


__all__ = ["HAD_INV", "emulator", "had_f32", "load_tensors", "manifest", "run_steps"]
