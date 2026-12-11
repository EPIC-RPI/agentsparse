"""What the published recipe made the kernel take (A2; `dk-export` at 3422a80,
recipe.md D1, D3, D5 and a framework limitation noted by the study).

- ``had`` (D1): equal to the export's ``dk_l1b.had_f32`` on seeded inputs at ``n = 8192``
  (frozen in ``model/dk_export_golden.json``: the export's code run once; its function
  normalises by the 8192 constant at every length, so only that length is its
  definition), to the exact rational
  reading of the declared order (``dk_exact.had``) and to the stand-in's own loop; the
  normalisation constants; the toys' export folds the same orthonormal matrix into
  ``down`` (so a toy with ``had`` computes the same function as one without).
- The rotary table at ``l1b`` (D3) byte-equal to the export's (Llama 3 scaling).
- ``-128`` codes in the head and the embedding (D5), through the packer into the
  stand-in and through the emulator, against float64.
- ``DkEmulator`` binds tensors at ``l1b`` when given (F3)."""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import dk_config as C
import dk_emu as E
import dk_exact as X
import dk_fp as F
import dk_pack
import dk_standin as S

f32 = np.float32
GOLDEN = json.loads(Path(__file__).with_name("dk_export_golden.json").read_text())


def _had_input(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, 0x4AD])
    return (rng.standard_normal(n) * 2.0 ** rng.integers(-20, 6, n)).astype(f32)


@pytest.mark.parametrize("case", GOLDEN["had"], ids=lambda c: f"n{c['n']}_s{c['seed']}")
def test_had_equals_the_exports(case):
    y = E.had(_had_input(case["n"], case["seed"]))
    assert hashlib.sha256(y.tobytes()).hexdigest() == case["sha256"]


@pytest.mark.parametrize("n", [8, 128])
def test_had_equals_the_exact_reading_and_the_stand_in(n):
    x = _had_input(n, 7)
    want = [X.bits(v) for v in X.had([X.f(float(v)) for v in x])]
    got = [f"{int(b):08x}" for b in E.had(x).view(np.uint32)]
    assert [w.lower().removeprefix("0x") for w in want] == got


    si = S.StandIn.__new__(S.StandIn)
    si.d = S.Defects()
    assert np.array_equal(np.array(si.hadamard(list(x)), dtype=f32).view(np.uint32),
                          E.had(x).view(np.uint32))
    si.d = S.Defects(had_reverse=True)              # the planted defect differs somewhere
    big = _had_input(1024, 8)
    assert not np.array_equal(np.array(si.hadamard(list(big)), dtype=f32), E.had(big))


def test_had_normalisation():
    assert E.had_inv(8192) == f32(1) / (f32(64) * f32(math.sqrt(2)))
    assert E.had_inv(1024) == f32(2.0 ** -5)                 # even log2 n: a power of two
    assert E.had_inv(128) == f32(1) / (f32(8) * f32(math.sqrt(2)))
    e0 = np.zeros(8, dtype=f32)
    e0[0] = 1
    assert np.all(E.had(e0) == E.had_inv(8))                 # first column of H, scaled
    with pytest.raises(ValueError):
        E.had_inv(96)


def test_toy_export_folds_the_hadamard():
    h = E.hadamard_matrix(128)
    assert np.allclose(h @ h, np.eye(128), atol=1e-12) and np.allclose(h, h.T)
    cfg = C.get("toy-B")
    assert cfg.HAD and C.get("toy-D").HAD and C.get("l1b").HAD
    assert not C.get("toy-A").p.get("HAD")
    rng = np.random.default_rng(3)
    a = rng.standard_normal(cfg.D_FF)
    w = rng.standard_normal((cfg.D_MODEL, cfg.D_FF))
    np.testing.assert_allclose((w @ h) @ (h @ a), w @ a, rtol=1e-9, atol=1e-9)


def test_rope_table_l1b_equals_the_exports():
    cfg = C.get("l1b")
    assert E.rope_freqs(cfg) == GOLDEN["rope"]["freqs"]
    tab = E.rope_table(cfg)
    assert list(tab.shape) == GOLDEN["rope"]["shape"]
    assert hashlib.sha256(tab.tobytes()).hexdigest() == GOLDEN["rope"]["sha256"]
    for p, row in GOLDEN["rope"]["rows"].items():
        assert [int(b) for b in tab[int(p)].view(np.uint32)] == row
    # the scaling matters: unscaled frequencies differ in the low-frequency half
    plain = [500000.0 ** (-2.0 * i / 64) for i in range(32)]
    assert plain[0] == E.rope_freqs(cfg)[0] and plain[31] != E.rope_freqs(cfg)[31]


def test_minus_128_in_head_and_embedding():
    """D5: the published head and embedding hold -128 codes (the toys' quant_row8 never
    makes one): head ``hi = -8, lo = 0``; embedding byte 0x80."""
    m = C.get("toy-B")
    t = E.make_tensors(m)
    t["w_head_hi"][5, :7] = -8
    t["w_head_lo"][5, :7] = 0
    t["emb"][7, :5] = -128
    t["w_head_hi"][6, :] = -8                     # a whole row at -128
    t["w_head_lo"][6, :] = 0
    from agentsparse.bridge.system import manifest as mf

    man = mf.load(Path(__file__).resolve().parents[0] / "systems" / "system_toyB.toml")
    emu = E.DkEmulator(man, tensors=t)
    images, _ = dk_pack.pack(t, m)
    si = S.StandIn(images, m, 8)
    assert list(si.head_rows[5][2][:7]) == [-8] * 7 and list(si.head_rows[5][3][:7]) == [0] * 7
    assert list(si.emb[7][2][:5]) == [-128] * 5
    # embedding row 7 against float64
    tsc = math.ldexp(float(t["m_emb"][7]), -int(t["e_emb"][7]))
    want = (t["emb"][7].astype(np.float64) * tsc).astype(f32)
    assert np.array_equal(emu.embed_row(7), want)
    assert np.array_equal(np.array(si.embed(7), dtype=f32), want)
    # the head rows 5 and 6 against exact integers
    rng = np.random.default_rng(9)
    c = rng.integers(0, 256, m.D_MODEL).astype(np.uint8)
    c[:7] = 255
    zp, s = 3, f32(0.01)
    logits = emu.lm_head(c, zp, s)
    w = 16 * t["w_head_hi"].astype(np.int64) + t["w_head_lo"].astype(np.int64)
    assert w[5, :7].tolist() == [-128] * 7 and set(w[6].tolist()) == {-128}
    xd = c.astype(np.int64) - zp
    for r in (5, 6):
        acc = int(t["m_head"][r]) * int(w[r] @ xd)
        want = f32(f32(acc) * f32(math.ldexp(float(s), -int(t["e_head"][r]))))
        assert logits[r] == want
    assert np.array_equal(np.array(si.lm_head([int(v) for v in c], zp, s), dtype=f32), logits)


def _l1b_scales(inv_ok: bool = True) -> dict:
    s_k = np.full((16, 8, 64), 0.03, dtype=f32)
    sig = np.full((16, 8), 2.0 ** -18, dtype=f32)
    inv_k = F.recip(s_k)
    if not inv_ok:
        inv_k = inv_k.copy()
        inv_k[3, 2, 1] = np.nextafter(inv_k[3, 2, 1], f32(0))
    return {"s_k": s_k, "inv_s_k": inv_k, "sigma": sig, "inv_sigma": F.recip(sig)}


def test_l1b_binds_tensors_when_given():
    """F3: at ``l1b`` the constructor no longer ignores ``tensors=`` (it binds them, so an
    incomplete dict is refused); without them it stays shape-checked only."""
    from agentsparse.bridge.system import manifest as mf

    man = mf.load(Path(__file__).resolve().parents[0] / "systems" / "system_l1b.toml")
    assert E.DkEmulator(man).t is None
    with pytest.raises(KeyError, match="gain|w_qkv0"):
        E.DkEmulator(man, tensors=_l1b_scales(), scale_rule="calibrated")


def test_l1b_refuses_the_toy_scale_rule():
    """A3 (`dk-export` F10): P6 is toy-only. At ``l1b`` tensors are refused unless
    declared calibrated (contract 6.3), the four scales must be there with ``inv =
    recip(scale)`` bit for bit, and the toys' export refuses to run; the toys take only
    P6's rule."""
    from agentsparse.bridge.system import manifest as mf

    root = Path(__file__).resolve().parents[1]
    man = mf.load(root / "model" / "systems" / "system_l1b.toml")
    with pytest.raises(ValueError, match="calibrated"):
        E.DkEmulator(man, tensors=_l1b_scales())                  # no rule declared
    with pytest.raises(ValueError, match="calibrated"):
        E.DkEmulator(man, tensors=_l1b_scales(), scale_rule="toy")
    with pytest.raises(KeyError, match="s_k"):
        E.DkEmulator(man, tensors={"gain": np.zeros((33, 2048), dtype=f32)},
                     scale_rule="calibrated")
    with pytest.raises(ValueError, match="recip"):
        E.DkEmulator(man, tensors=_l1b_scales(inv_ok=False), scale_rule="calibrated")
    with pytest.raises(ValueError, match="toy-only"):
        E.make_tensors(C.get("l1b"))
    toy = mf.load(root / "model" / "systems" / "system_toyB.toml")
    with pytest.raises(ValueError, match="refused"):
        E.DkEmulator(toy, scale_rule="calibrated")
    assert E.DkEmulator(toy, scale_rule="toy").t is not None


def test_exact_reading_is_independent():
    # dk_exact imports nothing of dk_emu: its had is a third reading
    assert "dk_emu" not in Path(X.__file__).read_text().split('"""', 2)[2]
    assert isinstance(X.had([Fraction(1), Fraction(0)])[0], Fraction)


@pytest.mark.parametrize("n,bits", [(128, 0x023504F3), (8192, 0x03B504F3)])
def test_exact_reading_uses_the_declared_flush_rule(n, bits):
    """a review: products in ``[2^-126 (1 - 2^-24), 2^-126 (1 - 2^-25))`` round up to the
    smallest normal under gradual underflow (the rule 5.1 keeps), but to 0 under "round
    with unbounded exponent, then flush" (rejected). ``had`` of ``[x, 0, ..]`` hits it."""
    x = np.zeros(n, dtype=f32)
    x[0] = np.uint32(bits).view(f32)
    want = E.had(x).view(np.uint32)
    assert int(want[0]) == 0x00800000
    if n == 8192:                                  # the exact loop at 8192: first element
        inv = X.r32(Fraction(1) / X.r32(Fraction(64) * X.f(math.sqrt(2.0))))
        got = X.mul(X.f(float(x[0])), inv)
        assert X.bits(got) == "0x00800000"
    else:
        got = [X.bits(v) for v in X.had([X.f(float(v)) for v in x])]
        assert got == [f"0x{int(b):08x}" for b in want]
    assert X.bits(X.mul(X.f(float(x[0])), X.f(float(E.had_inv(n))))) == "0x00800000"
