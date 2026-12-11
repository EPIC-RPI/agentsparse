"""d_qkv's golden functions on the kernel contract's worked examples (P9 (b), (c), 6.1's
v_quant row) and the word forms (3.2, 3.7)."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dk_qkv as Q  # noqa: E402

f32 = np.float32


def test_q_codes_p9b():
    q = np.array([[0.5, -1.25, 2.0, 0.1], [-3.0, 0.75, 0.0, 1.5]], f32)
    s_k = np.array([0.25, 0.5, 1.0, 2.0], f32)
    codes, kappa = Q.q_codes(q, s_k, Q.fl(0x3E38AA3B))
    assert codes.tolist() == [[5, -26, 85, 8], [-32, 16, 0, 127]]
    assert Q.bits(kappa) == 0x3B8B96DA and Q.kappa_ok(kappa)
    assert Q.F.kappa_fixed(kappa) == (35735, 23)


def test_kappa_ok_and_p9c():
    assert Q.F.kappa_fixed(Q.fl(0x3EFFFFFF)) == (32768, 16)
    assert Q.F.kappa_fixed(Q.fl(0x3F000080)) == (0x8001, 16)
    assert not Q.kappa_ok(Q.fl(0)) and not Q.kappa_ok(Q.fl(0x80800000))
    assert not Q.kappa_ok(Q.fl(0x07000000))      # exponent 14: kf 128
    assert Q.kappa_ok(Q.fl(0x07800000))          # exponent 15: kf 127
    assert Q.kappa_ok(Q.fl(0x47000000))          # exponent 142: kf 0
    assert not Q.kappa_ok(Q.fl(0x477FFFFF))      # exponent 142, the carry: kf -1
    assert not Q.kappa_ok(Q.fl(0x47800000))      # exponent 143: kf -1


def test_v_codes_6_1():
    codes, sv = Q.v_codes(np.array([0.5, -0.25, 0.125, -0.5, 0.3], f32), f32(2.0 ** 19))
    assert codes.tolist() == [127, -64, 32, -127, 76] and sv == 2064
    codes, sv = Q.v_codes(np.zeros(4, f32), f32(2.0 ** -30))
    assert codes.tolist() == [0] * 4 and sv == 1                 # s_v = 1, sv clamps low
    _, sv = Q.v_codes(np.array([1.0], f32), f32(2.0 ** 30))
    assert sv == 65535                                           # clamps high


def test_k_codes():
    k = np.array([1.0, -2.5, 300.0, 0.25], f32)
    assert Q.k_codes(k, np.array([1.0, 1.0, 1.0, 2.0], f32)).tolist() == [1, -2, 127, 0]


def test_entry_round_trip():
    hd = 16
    e = Q.Entry(bytes(range(64)), f32(0.5), f32(2.0), np.arange(hd, dtype=f32),
                np.arange(hd, dtype=f32) + 1, bytes(range(32)))
    raw = Q.entry_bytes(e, hd)
    back = Q.entry_of(raw, hd)
    assert back.desc == e.desc and back.seed == e.seed and back.sigma == e.sigma
    assert np.array_equal(back.s_k, e.s_k) and np.array_equal(back.inv_s_k, e.inv_s_k)


def test_tok_and_frame_words():
    p = Q.P(16, 64, 4, 2, 2, 16, 2)
    held = bytes(30) + b"\x07\x00"
    w = Q.tok_words(4160, 15, 7, 1, 3, np.arange(64) - 32, -np.arange(64), held, p)
    assert len(w) == 6 and w[-1] >> 256 == 1 and all(x >> 256 == 0 for x in w[:-1])
    assert (w[0] & 0xFFFFFFFF, (w[0] >> 32) & 0xFF, (w[0] >> 40) & 0xFFFF) == (4160, 15, 7)
    assert Q.bytes_of(w[3:5])[:2] == bytes([0, 0xFF])           # values two's complement
    tpl = bytearray(64)
    struct.pack_into("<H", tpl, Q.D_N_TAIL, 22)
    fw = Q.frame_words(bytes(tpl), 3, 35735, 23, np.ones((4, 64), np.int64), p)
    raw = Q.bytes_of(fw)
    assert len(fw) == 10 and struct.unpack_from("<HHbB", raw, Q.D_N_TAIL) == (25, 35735, 23, 4)
    assert raw[64:64 + 256] == bytes([1]) * 256


def test_frame_read_and_task_end():
    assert Q.frame_read([1, 2 | 1 << 256, 3], 256) == [1, 2 | 1 << 256]
    pd = {"W_E": 16, "HEAD_DIM": 64, "G_Q": 4, "N_KV": 2, "N_ENG": 2, "PAGE_T": 16, "L_MAX": 2}
    run = Q.qkv_task([Q.cmd_word(Q.OP_END, phase=15)], {}, pd)
    assert run.done == [Q.UNIT << 64 | 15 << 80]


def test_compute_refuses_a_non_finite_result():
    pd = {"W_E": 16, "HEAD_DIM": 16, "G_Q": 2, "N_KV": 1, "N_ENG": 1, "PAGE_T": 16, "L_MAX": 1}
    p = Q.params(pd)
    e = Q.Entry(bytes(64), f32(1), f32(1), np.ones(16, f32), np.ones(16, f32), bytes(32))
    y = np.ones(p.qkv_rows, f32)
    y[0] = np.inf
    c = Q.cmd_fields(Q.cmd_word(Q.OP_BUILD, arg1=p.qkv_rows))
    assert Q._compute(c, Q.vec_words(y, 16), Q.beats_of(Q.entry_bytes(e, 16)), {}, p) is None
