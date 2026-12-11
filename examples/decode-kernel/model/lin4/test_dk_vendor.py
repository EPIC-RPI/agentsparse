"""The vendored golden against the kernel study (contract 6.2).

Skips when the kernel study is not beside this one (``../decode-kernel``) and
``LIN4_KERNEL_STUDY`` does not name it. Otherwise it fails when:

- a vendored function's source differs from the kernel study's committed source (its HEAD;
  its working tree may be under edit by its own builder);
- a recorded file digest differs from the file at the recorded commit;
- the emulator no longer computes the accumulator by the expressions ``l4.lane_rows``
  uses (``DkEmulator.__init__``, ``_proj``, ``lm_head``);
- on the kernel's own toy-B and toy-D tensors, packed by the kernel's own packer, with
  the operand vectors the emulator produced in its own forward pass, ``l4.lane_rows``
  gives another accumulation than the emulator for any row of any port, or
  ``l4.port_stream`` writes other bytes than the kernel's ``pack``.
"""

from __future__ import annotations

import ast
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
import dk_vendor as V  # noqa: E402
import l4  # noqa: E402


def _kernel() -> Path | None:
    env = os.environ.get("LIN4_KERNEL_STUDY", "").strip()
    root = Path(env) if env else MODEL.parents[1] / "decode-kernel"
    return root if (root / "model" / "dk_emu.py").is_file() else None


KERNEL = _kernel()
pytestmark = pytest.mark.skipif(KERNEL is None, reason="the kernel study decode-kernel "
                                "is not beside this study (set LIN4_KERNEL_STUDY)")


def _committed(rel: str) -> str:
    """A kernel file at the kernel study's HEAD commit: its committed state, not a working
    tree its own builder may be editing."""
    return subprocess.run(["git", "-C", str(KERNEL), "show", f"HEAD:{rel}"],
                          capture_output=True, check=True, text=True).stdout


def _functions(src: str) -> dict[str, str]:
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body
            if isinstance(n, ast.FunctionDef)}


def test_copies_equal_the_kernel_source():
    mine = _functions((MODEL / "dk_vendor.py").read_text())
    for rel, names in V.COPIED.items():
        theirs = _functions(_committed(rel))
        for name in names:
            assert name in theirs, f"{rel}::{name} no longer exists in the kernel study"
            assert mine[name] == theirs[name], f"{rel}::{name} drifted: re-vendor it"


def test_constants_equal_the_kernel():
    pack = _committed("model/dk_pack.py")
    cfg = _committed("model/dk_config.py")
    assert f"MAGIC_ROW = {hex(V.MAGIC_ROW).upper().replace('X', 'x')}" in pack
    assert f"WORD = {V.WORD}" in pack
    assert f"MAGIC_XQ = {hex(V.MAGIC_XQ)}" in pack
    tree = ast.parse(cfg)
    found = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and any(getattr(t, "id", None) == "MATRIX" for t in n.targets)]
    assert found == [V.C.MATRIX]


def test_recorded_digests_match_the_commit():
    for rel, digest in V.SOURCE_FILES.items():
        blob = subprocess.run(["git", "-C", str(KERNEL), "show", f"{V.SOURCE_COMMIT}:{rel}"],
                              capture_output=True, check=True).stdout
        assert hashlib.sha256(blob).hexdigest() == digest, rel


@pytest.fixture(scope="module")
def kernel_modules():
    """The kernel's modules at the vendored commit (``kernel_frames.pinned_root``): the
    behavioural checks run on the code the copies were taken from; the source checks
    above read the kernel's current files."""
    import kernel_frames

    return kernel_frames.modules()


def test_emulator_accumulates_as_lane_rows_assumes():
    """In the kernel's committed emulator source (drift shows here first)."""
    src = _committed("model/dk_emu.py")
    cls = next(n for n in ast.parse(src).body
               if isinstance(n, ast.ClassDef) and n.name == "DkEmulator")
    fns = {f.name: ast.get_source_segment(src, f) for f in cls.body
           if isinstance(f, ast.FunctionDef)}
    init, proj, head = fns["__init__"], fns["_proj"], fns["lm_head"]
    assert ("np.repeat(m.astype(np.int64), c.GROUP, axis=1)" in init
            and "w.astype(np.int64) *" in init)
    assert 'self.w_head = (16 * self.t["w_head_hi"].astype(np.int64)' in init
    assert '+ self.t["w_head_lo"].astype(np.int64))' in init
    # the operand is code - z (K 3.3): l4.row_acc forms it the same way (parse_x)
    assert "acc = self.wm[key] @ (c.astype(np.int64) - z)" in proj
    assert ('acc = self.t["m_head"].astype(np.int64) * (self.w_head @ '
            '(c.astype(np.int64) - z))') in head


def _matrix(emu, name, ly):
    c = emu.cfg
    t = emu.t
    if name == "head":
        return l4.Matrix("head", c.L, c.D_MODEL, c.VOCAB, hi=t["w_head_hi"], lo=t["w_head_lo"],
                         m=t["m_head"], e=t["e_head"], layers=c.L)
    _, rows, d_in, _ = next(x for x in c.matrices() if x[0] == name)
    return l4.Matrix(name, ly, d_in, rows, w=t[f"w_{name}{ly}"], m=t[f"m_{name}{ly}"],
                     e=t[f"e_{name}{ly}"], layers=c.L)


@pytest.mark.parametrize("config", ["toyB", "toyD"])
def test_lane_rows_equal_the_emulator_on_its_own_tensors(kernel_modules, config):
    """Every matrix, layer and port: the kernel's own pack bytes, the emulator's own
    operand vectors and zero points (first prefill token), rows against the emulator."""
    import kernel_frames as K

    k = K.load(config)
    emu, images, index, caps = k["emu"], k["images"], k["index"], k["caps"]
    assert {m for m, _ in caps} == set(K.LIN_OPS.values())
    P_ = emu.cfg.P
    checked = 0
    for (name, ly), (xd, z) in caps.items():
        mat = _matrix(emu, name, ly)
        if name == "head":
            want = emu.t["m_head"].astype(np.int64) * (emu.w_head @ xd)
        else:
            want = emu.wm[f"{name}{ly}"] @ xd
        assert 0 <= (xd + z).min() and (xd + z).max() <= 255   # the codes the kernel sent
        for port in range(P_):
            plain = l4.port_stream(mat, port, P_)
            port_k, off = index[(name, ly, port)]
            assert port_k == port
            assert images[f"w_port{port}"][off:off + len(plain)] == plain, (name, ly, port)
            xw, ww, rc = K.frame({"kernel": config, "matrix": name, "layer": ly,
                                  "port": port})
            assert ww == l4.words_of(plain)              # the kernel's image, unchanged
            for i, (word, _) in enumerate(l4.lane_rows(xw, ww, rc)):
                r = port + i * P_
                assert (word >> 98) & 15 == 0, (name, ly, r)
                acc = l4.sext(word & l4.MASK48, 48)
                if r < mat.rows:
                    assert acc == int(want[r]), (name, ly, r)
                    checked += 1
                else:
                    assert (word >> 96) & 1 == 1 and acc == 0
    assert checked > 0
