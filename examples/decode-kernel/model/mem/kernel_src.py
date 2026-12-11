"""The kernel emulator's own images (the golden's inputs), from decode-kernel.

The kernel study's files are read at the commit pinned in ``study.toml`` ``[[depends]]``
(``kernel``), exported once with ``git archive`` into this study's build directory and
imported from there, never from its working tree (its own builder edits it). The
configuration is ``toy-D`` (``HEAD_DIM = 64``, ``P = 3``; kernel contract P10), with the
emulator's own seeded tensors (``dk_emu.make_tensors``) packed by its packer
(``dk_pack.pack``, ``dk_pack.pack_kv``): the weight ports, ``emb``, ``rope``, ``gains``,
``kvtab``, and the K/V tails of a prompt state the emulator computes (``prefill``).
This is how lin4's ``model/kernel_frames.py`` reads the same study (method copied).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

MODEL = Path(__file__).resolve().parent
STUDY = MODEL.parent
MANIFEST = "system_toyD.toml"


def pin() -> tuple[str, Path]:
    """``(commit, checkout)`` of the kernel study, from study.toml's ``[[depends]]``."""
    doc = tomllib.loads((STUDY / "study.toml").read_text())
    dep = next(d for d in doc.get("depends", []) if d["name"] == "kernel")
    env = os.environ.get("DK_KERNEL_STUDY", "").strip()
    return dep["commit"], (Path(env) if env else (STUDY / dep["path"]).resolve())


def pinned_root() -> Path:
    """The kernel study's files at the pinned commit (exported once, read-only use)."""
    from agentsparse import study

    commit, root = pin()
    dest = study.build_root(STUDY) / f"kernel-{commit[:12]}"
    if not (dest / "model" / "dk_emu.py").is_file():
        if not (root / "model" / "dk_emu.py").is_file():
            raise FileNotFoundError(f"the kernel study is not at {root} (DK_KERNEL_STUDY)")
        dest.mkdir(parents=True, exist_ok=True)
        tar = subprocess.run(["git", "-C", str(root), "archive", commit, "model",
                              "hw/layout", "study.toml", MANIFEST],
                             capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
    return dest


def modules():
    """The pinned ``dk_emu``, ``dk_pack``, ``dk_kv``, ``dk_run``, ``dk_standin``."""
    root = pinned_root()
    if str(root / "model") not in sys.path:
        sys.path.insert(0, str(root / "model"))
    import dk_emu
    import dk_kv
    import dk_pack
    import dk_run
    import dk_standin
    return dk_emu, dk_pack, dk_kv, dk_run, dk_standin


@lru_cache(maxsize=1)
def load(n_prompt: int = 24, n_append: int = 12) -> dict[str, Any]:
    """The toy-D emulator's images. ``hist`` holds the K/V words ``[L, n, N_KV, 1 + 2 HD]``
    of ``n_prompt + n_append`` tokens the emulator prefilled; the prompt image ``kv`` holds
    the first ``n_prompt`` (with room for the appends), ``kv_full`` all of them (what the
    appends must leave), ``kvtab`` the held-beat seeds of the prompt."""
    dk_emu, dk_pack, _, dk_run, dk_standin = modules()
    emu = dk_run.emulator(dk_run.manifest(MANIFEST))
    cfg = emu.cfg
    images, index = dk_pack.pack(emu.t, cfg)
    tokens = dk_run.prompt_tokens(5, cfg.VOCAB, n_prompt + n_append)
    state = emu.prefill(tokens)
    hist = np.asarray(dk_standin.words_from_state(state))
    cap = n_prompt + n_append
    kv = dk_pack.pack_kv(hist[:, :n_prompt], cfg, cap, images["kvtab"])
    kv_full = dk_pack.pack_kv(hist, cfg, cap)
    return {"emu": emu, "cfg": cfg, "images": images, "index": index, "hist": hist,
            "kv": kv, "kv_full": kv_full, "n_prompt": n_prompt, "n_append": n_append,
            "tokens": tokens}


__all__ = ["load", "modules", "pin", "pinned_root"]
