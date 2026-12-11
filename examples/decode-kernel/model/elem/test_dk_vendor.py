"""The vendored golden against the kernel study (contract 6, as lin4 does it).

Skips when the kernel study is not beside this one (``../decode-kernel``) and
``DK_KERNEL_STUDY`` does not name it. Otherwise it fails when:

- a vendored definition's source differs from the kernel study's committed source (its
  HEAD; its working tree may be under edit by its own builder);
- a recorded file digest differs from the file at the recorded commit;
- the emulator's methods this study restates (``DkEmulator.rmsnorm``, ``add``, the
  rounding of ``_act`` and the manifest's rule) no longer read as ``dk_elem`` restates them;
- on seeded inputs the copies compute other bits than the kernel's own functions at the
  vendored commit.
"""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

MODEL = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
import dkv_emu  # noqa: E402
import dkv_fp  # noqa: E402
import dkv_pack  # noqa: E402
import kernel_caps  # noqa: E402

KERNEL = kernel_caps.kernel_root()
pytestmark = pytest.mark.skipif(KERNEL is None, reason="the kernel study decode-kernel "
                                "is not beside this study (set DK_KERNEL_STUDY)")
VENDORED = (dkv_fp, dkv_emu, dkv_pack)


def _committed(rel: str, rev: str = "HEAD") -> bytes:
    return subprocess.run(["git", "-C", str(KERNEL), "show", f"{rev}:{rel}"],
                          capture_output=True, check=True).stdout


def _defs(src: str) -> dict[str, str]:
    out = {}
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = ast.get_source_segment(src, n)
        elif isinstance(n, ast.Assign):
            names = [t.id for t in n.targets if isinstance(t, ast.Name)]
            names += [e.id for t in n.targets if isinstance(t, ast.Tuple) for e in t.elts]
            out[",".join(names)] = ast.get_source_segment(src, n)
        elif isinstance(n, ast.AnnAssign):
            out[n.target.id] = ast.get_source_segment(src, n)
    return out


@pytest.mark.parametrize("mod", VENDORED, ids=lambda m: m.__name__)
def test_copies_equal_the_kernel_source(mod):
    mine = _defs(Path(mod.__file__).read_text())
    theirs = _defs(_committed(mod.SOURCE_FILE).decode())
    for name in mod.COPIED:
        assert name in theirs, f"{mod.SOURCE_FILE}::{name} no longer exists in the kernel"
        assert mine[name] == theirs[name], f"{mod.SOURCE_FILE}::{name} drifted: re-vendor it"


@pytest.mark.parametrize("mod", VENDORED, ids=lambda m: m.__name__)
def test_recorded_digest_matches_the_commit(mod):
    blob = _committed(mod.SOURCE_FILE, mod.SOURCE_COMMIT)
    assert hashlib.sha256(blob).hexdigest() == mod.SOURCE_SHA256


def test_restated_methods_read_as_restated():
    """The emulator methods ``dk_elem`` restates, in the kernel's committed source."""
    src = _committed("model/dk_emu.py").decode()
    cls = next(n for n in ast.parse(src).body
               if isinstance(n, ast.ClassDef) and n.name == "DkEmulator")
    fns = {f.name: ast.get_source_segment(src, f) for f in cls.body
           if isinstance(f, ast.FunctionDef)}
    assert "ms = F.ftz(self.sum_sq(x) * x.dtype.type(1.0 / self.D))" in fns["rmsnorm"]
    assert "r = self.rsqrt(F.ftz(ms + f32(self.cfg.RMS_EPS)))" in fns["rmsnorm"]
    assert "return F.ftz(F.ftz(x * x.dtype.type(r)) * g)" in fns["rmsnorm"]
    assert "return F.ftz(a + b)" in fns["add"]
    assert "v, z, s, _ = act_quant(x, self.bits)" in fns["_act"]
    assert "zero_point=int(z)" in fns["_act"]
    for m in ("system_toyB.toml", "system_toyD.toml"):
        man = _committed(m).decode()
        assert 'rule = {rounding = "half_even", qmin = 0, qmax = 255' in man


@pytest.fixture(scope="module")
def kernel():
    """The kernel's dk_fp, dk_emu and dk_pack at the vendored commit."""
    root = kernel_caps.pinned_root()
    sys.path.insert(0, str(root / "model"))
    import dk_emu
    import dk_fp
    import dk_pack
    return dk_fp, dk_emu, dk_pack


def test_copies_compute_the_kernel_bits(kernel):
    kf, ke, kp = kernel
    rng = np.random.default_rng(5)
    x = (rng.standard_normal(4096) * 2.0 ** rng.integers(-60, 60, 4096)).astype(np.float32)
    pos = np.abs(x) + np.float32(1e-30)
    assert np.array_equal(dkv_fp.recip(x).view(np.uint32), kf.recip(x).view(np.uint32))
    assert np.array_equal(dkv_fp.rsqrt(pos[:300]).view(np.uint32),
                          kf.rsqrt(pos[:300]).view(np.uint32))
    s = rng.uniform(-20, 20, 4096).astype(np.float32)
    assert np.array_equal(dkv_fp.sigmoid(s).view(np.uint32), kf.sigmoid(s).view(np.uint32))
    assert dkv_fp.sigmoid_sha256() == kf.SIG_SHA256 == dkv_fp.SIG_SHA256
    g = rng.standard_normal(2048).astype(np.float32)
    assert np.array_equal(dkv_emu.sum_sq(g), ke.sum_sq(g))
    acc = rng.integers(-(2**47), 2**47, 512)
    e = rng.integers(-20, 60, 512)
    assert np.array_equal(dkv_emu.row_scale(acc, np.float32(0.01), e).view(np.uint32),
                          ke.row_scale(acc, np.float32(0.01), e).view(np.uint32))
    for b in (4, 8):
        mine, theirs = dkv_emu.act_quant(g, b), ke.act_quant(g, b)
        assert all(np.array_equal(np.asarray(a), np.asarray(t)) for a, t in zip(mine, theirs))
    assert dkv_pack.xq_words([1, 2, 3], 4, site=2) == kp.xq_words([1, 2, 3], 4, site=2)
