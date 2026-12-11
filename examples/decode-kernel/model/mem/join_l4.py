"""The joined test: w_rd feeding the real lane group (lin4's ``l4_unit``).

For a matrix stripe of the kernel's toy-D image (port, matrix, layer), this writes:

- ``cmd``: the ``w_rd STREAM`` of the stripe (base beat and beats from contract 3.6, as
  ``mem_cases._layer_bases``), then END;
- ``x``: the S8 activation frame the emulator fed that matrix on its first prompt
  token (captured from the pinned emulator's forward pass, as lin4's
  ``model/kernel_frames.py`` does: its ``capture``);
- ``mem``: the whole port image;
- ``rows``: the lane group's row words for that frame, from lin4's own golden
  (``l4_unit.run``, lin4 at the pin of study.toml ``[[depends]] lin4``), and its
  ``cfg_user``.

The stripe w_rd streams is checked against lin4's own stripe (``kernel_frames.frame``'s
weight words) here: the two pins (kernel 09010c7 here, ba32df0 in lin4) must give the same
weight bytes (K1 changed only the K/V images). lin4's model runs in its own process (its
``config`` module is not this study's).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import kernel_src
import mem_cases as C
import numpy as np

MODEL = Path(__file__).resolve().parent
POINTS = {"j_qkv1": ("qkv", 1, 1), "j_o0": ("o", 0, 2), "j_head": ("head", None, 2)}

_RUN = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import l4_unit as U, kernel_frames as KF
req = json.loads(sys.stdin.read())
xw, ww, rc = KF.frame(req["point"])
cfg = U.cfg_user(rc)
rows = U.run(xw + ww, {}, cfg)
print(json.dumps({"xw": [hex(w) for w in xw], "ww": [hex(w) for w in ww], "cfg": cfg,
                  "rows": [hex(w) for w in rows]}))
"""


def lin4_root() -> Path:
    """lin4's files at the pinned commit, exported once into this study's build dir."""
    from agentsparse import study

    doc = tomllib.loads((MODEL.parent / "study.toml").read_text())
    dep = next(d for d in doc["depends"] if d["name"] == "lin4")
    src = (MODEL.parent / dep["path"]).resolve()
    dest = study.build_root(MODEL.parent) / f"lin4-{dep['commit'][:12]}"
    if not (dest / "model" / "l4_unit.py").is_file():
        dest.mkdir(parents=True, exist_ok=True)
        tar = subprocess.run(["git", "-C", str(src), "archive", dep["commit"], "model",
                              "study.toml"], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
    return dest


def lin4_frame(matrix: str, layer: int | None, port: int) -> dict:
    root = lin4_root()
    _, commit_root = kernel_src.pin()[0], kernel_src.pinned_root()
    point = {"kernel": "toyD", "matrix": matrix, "port": port, "layer": layer or 0}
    # lin4's kernel_frames reads the kernel study at its own pin, beside it
    env = {"LIN4_KERNEL_STUDY": str(kernel_src.pin()[1]), "PATH": "/usr/bin:/bin",
           "ASP_BUILD_DIR": str(commit_root.parent)}
    out = subprocess.run([sys.executable, "-c", _RUN, str(root / "model")],
                         input=json.dumps({"point": point}), capture_output=True, text=True,
                         check=True, env=env, cwd=root)
    d = json.loads(out.stdout.strip().splitlines()[-1])
    return {k: ([int(x, 16) for x in v] if isinstance(v, list) else v) for k, v in d.items()}


def cases() -> dict:
    import dk_mem as M

    k = kernel_src.load()
    cfg = k["cfg"]
    bases = C._layer_bases(cfg)
    out = {}
    for name, (matrix, layer, port) in POINTS.items():
        key = (matrix, cfg.L if matrix == "head" else layer)
        base, beats = bases[key]
        img = k["images"][f"w_port{port}"]
        f = lin4_frame(matrix, layer, port)
        stripe = M.beats_of(img)[base:base + beats]
        assert stripe == f["ww"], f"{name}: w_rd's stripe is not lin4's"
        cmds = [M.cmd_word(1, layer=key[1], arg0=base, arg1=beats), M.cmd_word(M.OP_END)]
        x = [w | (int(i == len(f["xw"]) - 1) << 256) for i, w in enumerate(f["xw"])]
        rows = [w | (int(i == len(f["rows"]) - 1) << 128) for i, w in enumerate(f["rows"])]
        out[name] = {"cmd": cmds, "x": x, "rows": rows, "cfg": f["cfg"], "mem": img}
    return out


def write(out: Path) -> None:
    """One directory a point: cmd.bin, x.bin, rows.bin (stream words as in
    mem_cases.WIDTH: x 257 bits, rows 129), mem.bin, meta.json (n_*, cfg_user)."""
    widths = {"cmd": 128, "x": 257, "rows": 129}
    for name, c in cases().items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for s, w in widths.items():
            n = -(-w // 8)
            (d / f"{s}.bin").write_bytes(b"".join(int(v).to_bytes(n, "little") for v in c[s]))
        (d / "mem.bin").write_bytes(c["mem"])
        (d / "meta.json").write_text(json.dumps({"case": name, "n_cmd": len(c["cmd"]),
                                                 "n_x": len(c["x"]), "n_rows": len(c["rows"]),
                                                 "cfg_user": c["cfg"]}) + "\n")
        print(name, len(c["x"]), "x words,", len(c["rows"]), "rows, cfg", hex(c["cfg"]))


if __name__ == "__main__":
    write(Path(sys.argv[1]))
    np.zeros(0)
