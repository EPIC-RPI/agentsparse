"""The kernel emulator's own tensors at the element ops, captured from its forward pass.

For a configuration (``toyB`` / ``toyD``) the decode-kernel emulator is built from its own
manifest with its own seeded tensors, a short prompt runs through ``prefill``, and every
call of an element op is recorded with its arguments and its result: ``rmsnorm``, the five
activation quantisers, the five projections (their ``row_scale``: the accumulators and row
exponents rebuilt from the emulator's own weights), ``rope``, ``swiglu``, ``add`` and
``argmax``, and since the kernel's A2 revision ``had``. The vector writer turns them into task commands; ``model/test_dk_elem.py``
checks the golden task functions reproduce every recorded result.

The kernel study must be beside this one (``../decode-kernel``) or named by
``DK_KERNEL_STUDY``. Its files are read at the commit d_had's golden is pinned to
(``dkv_had.SOURCE_COMMIT``, ba7f0fa: the emulator with ``had``; the other vendored
definitions, pinned at ba32df0, are unchanged there: ``model/test_dk_vendor.py``), exported once with ``git archive`` into this study's build
directory, never from its working tree (the pattern of ``lin4``, a framework limitation noted by the study).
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
import dkv_had  # noqa: E402

MANIFESTS = {"toyB": "system_toyB.toml", "toyD": "system_toyD.toml"}
OPS = ("rmsnorm", "attn_in_quant", "o_in_quant", "mlp_in_quant", "down_in_quant",
       "head_in_quant", "qkv_proj", "o_proj", "gu_proj", "down_proj", "lm_head", "rope",
       "swiglu", "had", "add", "argmax")
PROJ = {"qkv_proj": "qkv", "o_proj": "o", "gu_proj": "gu", "down_proj": "down"}


def kernel_root() -> Path | None:
    env = os.environ.get("DK_KERNEL_STUDY", "").strip()
    root = Path(env) if env else MODEL.parents[1] / "decode-kernel"
    return root if (root / "model" / "dk_emu.py").is_file() else None


def pinned_root() -> Path:
    """The kernel study's files at the vendored commit (exported once)."""
    from agentsparse import study

    root = kernel_root()
    if root is None:
        raise FileNotFoundError("the kernel study decode-kernel is not beside this "
                                "study (set DK_KERNEL_STUDY)")
    commit = dkv_had.SOURCE_COMMIT
    dest = study.build_root(MODEL.parent) / f"kernel-{commit[:12]}"
    if not (dest / "model" / "dk_emu.py").is_file():
        dest.mkdir(parents=True, exist_ok=True)
        tar = subprocess.run(["git", "-C", str(root), "archive", commit, "model", "hw/layout", "study.toml",
                              *MANIFESTS.values()], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
    return dest


def modules():
    root = pinned_root()
    if str(root / "model") not in sys.path:
        sys.path.insert(0, str(root / "model"))
    import dk_emu
    import dk_fp
    import dk_run
    return dk_emu, dk_fp, dk_run


@lru_cache(maxsize=2)
def load(config: str, tokens: int = 2) -> dict[str, Any]:
    """``{"emu": emulator, "calls": [(op, args, result), ...]}`` of a ``tokens``-token
    prefill of configuration ``config``; projections carry ``(acc, s_x, e)`` as args."""
    _, _, dk_run = modules()
    emu = dk_run.emulator(dk_run.manifest(MANIFESTS[config]))
    calls: list[tuple[str, tuple, Any]] = []
    orig = emu._call_op

    def spy(decl, fn, args, kw):
        res = orig(decl, fn, args, kw)
        if decl.name in OPS:
            calls.append((decl.name, _args(emu, decl.name, args, kw), res))
        return res

    emu._call_op = spy
    try:
        emu.prefill(dk_run.prompt_tokens(1, emu.cfg.VOCAB)[:tokens])
    finally:
        del emu._call_op
    return {"emu": emu, "calls": calls}


def _args(emu, name: str, args: tuple, kw: dict) -> tuple:
    """The op's arguments, a projection's as the accumulators the row scale receives."""
    t = emu.t
    if name in PROJ:
        c, z, s, layer = args[0], int(args[1]), args[2], int(args[3])
        acc = emu.wm[f"{PROJ[name]}{layer}"] @ (np.asarray(c, np.int64) - z)
        return (acc, np.float32(s), t[f"e_{PROJ[name]}{layer}"])
    if name == "lm_head":
        c, z, s = args[0], int(args[1]), args[2]
        acc = t["m_head"].astype(np.int64) * (emu.w_head @ (np.asarray(c, np.int64) - z))
        return (acc, np.float32(s), t["e_head"])
    if name == "rope":
        return (np.array(args[0]), t["rope"][int(args[1])])
    return tuple(np.array(a) if isinstance(a, np.ndarray) else a for a in args)
