"""HADQ (contract 6.1 ``down_in_hadq``): the emulator's integer functions against `dk-elem`
dk-elem's hadfx work (commit 8f4d685) ``model/dk_hadq.py`` (skipped where that checkout is absent), and the
fused op's place in a layer."""

from __future__ import annotations

import math
import subprocess
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import dk_emu as E

HADFX = Path(os.environ.get("DK_HADFX", "hadfx"))  # a checkout of the element study's hadfx-base (not published)
PIN = "8f4d685"


def _golden(tmp_path):
    if not (HADFX / ".git").exists():
        pytest.skip("dk-elem's hadfx checkout is not here")
    golden = [f"model/{f}.py" for f in ("dk_hadq", "dk_elem", "dkv_had", "dkv_pack", "dkv_emu",
                                         "dkv_fp")]
    same = subprocess.run(["git", "-C", str(HADFX), "diff", "--quiet", PIN, "--", *golden])
    assert same.returncode == 0, f"the checkout's golden files are not {PIN}'s: re-pin"
    sys.path.insert(0, str(HADFX / "model"))
    for m in ("dk_hadq", "dk_elem", "dkv_had", "dkv_pack", "dkv_emu", "dkv_fp"):
        sys.modules.pop(m, None)
    import dk_elem as D
    import dk_hadq as Q
    import dkv_had as HH
    sys.path.pop(0)
    return D, Q, HH


def test_bit_identical_to_dk_hadq(tmp_path):
    D, Q, HH = _golden(tmp_path)
    rng = np.random.default_rng(7)
    n, rows = 1024, 0
    for W in (20, 24):
        p = {"HQ_W": W, "HQ_MODE": 0, "HQ_SHIFT": 0, "HQ_MQ": 8}
        for scale in (1e-4, 1.0, 300.0, 0.0):
            x = (rng.standard_normal(n) * scale).astype(np.float32)
            x[5] = np.float32(1e-40) if scale else 0      # a subnormal: 0
            f = E.hq_scale_exp(max(float(np.abs(x).max()), 1e-30) / 4, W)   # some saturate
            u = x.view(np.uint32).astype(np.uint64)
            q, sat = E.hq_to_fixed(u, f, W)
            qg, satg = Q.to_fixed(u, f, W)
            assert np.array_equal(q, qg) and sat == satg
            y = E.hq_butterflies(q)
            assert np.array_equal(y, Q.butterflies(qg, 0))
            v, z, r = E.hq_codes(y, 255, 8)
            cg, zg, rg, _ = Q.fused_codes(y, 255, p)
            assert list(np.clip(v + z, 0, 255)) == cg and z == zg and r == rg
            if r:
                t = E.hq_i2f_scaled(r, f)
                assert t == Q.i2f_scaled(r, Q.fq_of(f, n, p))[0]
                s = E.F.ftz(E.F.ftz(np.uint32(t).view(np.float32) * E.had_inv(n))
                            * np.float32(1.0 / 255))
                sg, _ = D.fmul(D.fmul(t, int(D.bits(HH.had_inv(n))))[0], Q.RCP[255])
                assert int(np.float32(s).view(np.uint32)) == sg
            rows += 1
    assert rows == 8


def test_scale_exp_is_the_largest_fitting_power():
    for a in (1e-3, 0.75, 1.0, 1144.44, 2.0 ** 20):
        for w in (16, 24):
            f = E.hq_scale_exp(a, w)
            top = (1 << (w - 1)) - 1
            assert math.ldexp(a, f) <= top < math.ldexp(a, f + 1)
