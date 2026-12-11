"""The worked examples of contract PROPOSED P9 (a review, items 5 and 9): each
expected value is printed in the contract as binary32 bits, re-derived here by the exact
rational helper `dk_exact` (which imports no emulator code), and reproduced by the
emulator's op."""

from __future__ import annotations

from fractions import Fraction as Q

import numpy as np
import pytest

import dk_emu as E
import dk_exact as X
import dk_fp as F
import dk_pack

f32 = np.float32


def ebits(a) -> list[str]:
    return ["0x%08x" % int(v) for v in np.asarray(a, dtype=np.float32).view(np.uint32)
            .reshape(-1)]


def xbits(a) -> list[str]:
    return [X.bits(v) for v in a]


KAPPA_C64 = np.uint32(0x3e38aa3b).view(np.float32)        # f32(log2(e) / sqrt(64)), P4


def test_p9a_rope():
    x, row = [1.5, -0.75, 2.0, 0.25], [0.8, 0.96, 0.6, 0.28]   # cos[0..1], sin[0..1]
    want = ["0x00000000", "0xbf4a3d70", "0x40200000", "0x3cf5c288"]
    assert xbits(X.rope([X.f(v) for v in x], [X.f(v) for v in row[:2]],
                        [X.f(v) for v in row[2:]])) == want
    assert ebits(E.rope_apply(np.array(x, f32), np.array(row, f32))) == want


def test_p9b_q_quant_and_kappa_fixed():
    q = [[0.5, -1.25, 2.0, 0.1], [-3.0, 0.75, 0.0, 1.5]]
    s_k = [0.25, 0.5, 1.0, 2.0]
    codes = [[5, -26, 85, 8], [-32, 16, 0, 127]]
    vals, kap = X.q_quant([[X.f(v) for v in r] for r in q], [X.f(v) for v in s_k],
                          Q(float(KAPPA_C64)))
    assert [[X.rne(v) for v in r] for r in vals] == codes
    assert X.bits(kap) == "0x3b8b96da" and X.kappa_fixed(kap) == (35735, 23)
    ev, ek = E.q_quant(np.array(q, f32), np.array(s_k, f32), KAPPA_C64)
    assert [ebits(r) for r in ev] == [xbits(r) for r in vals]
    assert [[int(c) for c in r] for r in F.rne(ev)] == codes
    assert ebits([ek]) == ["0x3b8b96da"] and F.kappa_fixed(ek) == (35735, 23)


def test_p9c_kappa_fixed_carry():
    k = np.uint32(0x3effffff).view(np.float32)              # significand all ones
    assert F.kappa_fixed(k) == X.kappa_fixed(Q(float(k))) == (32768, 16)


def test_p9d_v_quant_has_no_key_scale():
    v = [0.5, -0.25, 0.125, -0.5, 0.3]
    vals, svv = X.v_quant([X.f(t) for t in v], Q(2) ** 19)
    assert [X.rne(t) for t in vals] == [127, -64, 32, -127, 76]   # -63.5 -> -64 (even)
    assert float(svv) == 2064.1259765625 and X.rne(svv) == 2064
    ev, esv = E.v_quant(np.array(v, f32), f32(2.0 ** 19))
    assert ebits(ev) == xbits(vals) and esv == float(svv)


WORDS = [[20000, 1, 2, 3, 4, 10, -10, 20, 5], [15000, -3, 4, 0, 2, -5, 7, 1, 0],
         [30000, 5, -1, 2, -3, 3, 3, -3, 9]]
QC = [10, -20, 30, 5]
ACC = [15111990000, -2869650000, 14981490000, 22858920000]
DEN = 132040


def test_p9e_dense_attention():
    acc, den = X.attend(QC, X.f("0.01"), WORDS, 4)
    assert (acc, den) == (ACC, DEN)
    assert X.kappa_fixed(X.f("0.01")) == (41943, 22)
    ea, ed = E.attend_dense(np.array([QC]), f32(0.01), np.array(WORDS), 4)
    assert [int(a) for a in ea[0]] == ACC and int(ed[0]) == DEN


def test_p9f_attn_norm():
    want = ["0x3e5f890c", "0xbd29ca5f", "0x3e5d9ae0", "0x3ea9104b"]
    assert xbits(X.attn_norm(ACC, DEN, Q(1, 2 ** 19))) == want
    assert ebits(E.attn_norm(np.array(ACC), np.array(DEN), f32(2.0 ** -19))) == want


def test_p9g_swiglu():
    g, u = [-20.0, -1.5, 0.0, 0.7, 3.25, 16.0], [1.0, 2.0, -1.0, 0.5, -0.25, 3.0]
    want = ["0x80000000", "0xbf0c1a52", "0x80000000", "0x3e6f79b6", "0xbf483c6b",
            "0x42400000"]
    assert xbits(X.swiglu([X.f(t) for t in g], [X.f(t) for t in u])) == want
    assert ebits(E.swiglu(np.array(g, f32), np.array(u, f32))) == want


def test_p9h_argmax():
    assert E.argmax_c30(np.array([-0.0, 0.0, -1.0], f32)) == 1     # +0 above -0
    assert E.argmax_c30(np.array([2.5, 2.5, 1.0], f32)) == 0       # the lower id
    with pytest.raises(F.NonFinite):
        E.argmax_c30(np.array([1.0, np.nan], f32))


def test_ambiguity_sum_sq_order():
    """S = T(p0..p7) + T(p8..p15); the 'fold the halves first' reading differs."""
    x = [0.0] * 16
    x[0], x[4], x[12] = 1.0, 2.0 ** -12, 2.0 ** -12
    assert X.bits(X.sum_sq([X.f(t) for t in x])) == "0x3f800000"
    assert ebits([E.sum_sq(np.array(x, f32))]) == ["0x3f800000"]
    p = [X.mul(X.f(t), X.f(t)) for t in x]
    folded = [X.add(p[i], p[i + 8]) for i in range(8)]

    def tree(v):
        return v[0] if len(v) == 1 else X.add(tree(v[:len(v) // 2]), tree(v[len(v) // 2:]))

    assert X.bits(tree(folded)) == "0x3f800001"


def test_ambiguity_flush_keeps_the_sign():
    assert ebits([F.ftz(f32(2.0 ** -70) * f32(2.0 ** -70))]) == ["0x00000000"]
    assert ebits([F.ftz(f32(-2.0 ** -70) * f32(2.0 ** -70))]) == ["0x80000000"]


def test_ambiguity_no_subnormal_table_reaches_an_op():
    import dk_config as C

    t = E.make_tensors(C.get("toy-B"))
    t["gain"] = t["gain"].copy()
    t["gain"][0, 3] = f32(1e-39)
    with pytest.raises(ValueError, match="subnormal"):
        dk_pack.pack(t, C.get("toy-B"))


def test_ambiguity_head_row_layer_field_is_L():
    import dk_config as C

    cfg = C.get("toy-B")
    h = dk_pack.header(0, 5, 4, cfg.L, d_in=cfg.D_MODEL, head=True, m_row=7)
    assert h[6] == cfg.L == 2 and h[5] == 4 and (h[7] >> 1) & 1 == 1
    assert int.from_bytes(h[12:14], "little") == cfg.D_MODEL == 64     # [111:96] d_in (U1)
    assert not any(h[14:])                                              # [255:112] 0


def test_non_finite_is_status_3():
    with pytest.raises(F.NonFinite):
        E.row_scale(np.array([1000]), f32(1.0), np.array([-128]))
    with pytest.raises(F.NonFinite):
        F.ftz(f32(3e38) + f32(3e38))
    import dk_standin as S

    with pytest.raises(FloatingPointError, match="status 3"):
        S.z(f32(3e38) * f32(10))


def test_non_finite_names_the_op(toyb):
    m, emu, _, _ = toyb
    big = np.full(emu.cfg.D_MODEL, 3e38, dtype=f32)
    with pytest.raises(F.NonFinite, match="status 3 at op"):
        emu.run_layer(0, big, {"k_new": np.zeros((1, 2, 16), np.int8),
                               "v_new": np.zeros((1, 2, 16), np.int8),
                               "sv_new": np.ones((1, 2), np.uint16)}, 0)


def test_kvtab_stride_arithmetic():
    import dk_config as C

    assert [C.get(n).KVTAB_STRIDE for n in ("toy-B", "toy-D", "l1b")] == [256, 640, 640]
    assert 96 + 8 * 64 + 32 == 640 and 96 + 8 * 16 + 32 == 256
