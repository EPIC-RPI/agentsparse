"""The S8 activation stream writer (`dk_pack.xq_words`, contract 3.2 as revised U1; the
lin4 study vendors it) and the row header's ``d_in`` field (3.3, revised U1)."""

from __future__ import annotations

import numpy as np
import pytest

import dk_config as C
import dk_emu as E
import dk_fp as F
import dk_pack
import dk_standin as S


def test_header_and_data_words_by_hand():
    codes = list(range(64))
    w = dk_pack.xq_words(codes, 7, site=2, s_x_bits=0x3E800000)
    assert len(w) == 3
    h = w[0]
    assert h & 0xFFFFFFFF == 0x3E800000 and (h >> 32) & 0xFF == 7 and (h >> 40) & 1 == 0
    assert (h >> 48) & 0xFFFF == 2 and (h >> 64) & 0xFFFFFFFF == 64
    assert (h >> 96) & 0xFFFFFFFF == 0x58510001 and h >> 128 == 0
    assert w[1] & 0xFF == 0 and (w[1] >> 8 * 31) & 0xFF == 31 and (w[2] >> 8) & 0xFF == 33


def test_codes_from_the_emulators_quantiser():
    x = np.random.default_rng(4).standard_normal(64).astype(np.float32)
    v, z, s, _ = E.act_quant(x, 8)
    codes = np.clip(F.rne(v) + z, 0, 255)
    w = dk_pack.xq_words(codes, int(z), site=C.MATRIX["qkv"],
                         s_x_bits=int(np.float32(s).view(np.uint32)))
    back = [(w[1 + c // 32] >> (8 * (c % 32))) & 0xFF for c in range(64)]
    assert back == [int(c) for c in codes] and (w[0] >> 32) & 0xFF == z


def test_four_bit_mode_and_refusals():
    w = dk_pack.xq_words([15, 0, 3] + [0] * 61, 2, site=4, a4=True)
    assert (w[0] >> 40) & 1 == 1 and w[1] & 0xFF == 15
    with pytest.raises(ValueError):
        dk_pack.xq_words([16] + [0] * 63, 0, site=0, a4=True)
    with pytest.raises(ValueError):
        dk_pack.xq_words([256] + [0] * 63, 0, site=0)


def test_every_row_carries_d_in_and_a_wrong_one_is_refused(toyb):
    _, emu, images, index = toyb
    cfg = emu.cfg
    for name, rows, d_in, _ in cfg.matrices():
        port, off = index[(name, 1, cfg.padded(rows) - 1)]
        hdr = images[f"w_port{port}"][off:off + 32]
        assert int.from_bytes(hdr[12:14], "little") == d_in
    port, off = index[("down", 0, 0)]
    buf = bytearray(images[f"w_port{port}"])
    buf[off + 12] ^= 0x40                          # d_in 128 -> 192
    with pytest.raises(RuntimeError, match="status 2"):
        S.StandIn({**images, f"w_port{port}": bytes(buf)}, cfg)
