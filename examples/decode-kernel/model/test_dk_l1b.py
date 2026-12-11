"""l1b: accepted as a configuration and shape-checked only (no weights, no 1B step): the
manifest validates, the emulator constructs and reports every tensor's shape, refuses to
run a layer, and the layout arithmetic reproduces contract.md section 3.6."""

from __future__ import annotations

import pytest

import dk_config as C
import dk_run as R


@pytest.fixture(scope="module")
def l1b():
    m = R.manifest("system_l1b.toml")
    return m, R.emulator(m)


def test_shapes(l1b):
    _, emu = l1b
    sh = emu.shapes()
    assert sh["w_qkv0"] == (3072, 2048) and sh["m_qkv0"] == (3072, 64)
    assert sh["w_o15"] == (2048, 2048) and sh["w_gu15"] == (16384, 2048)
    assert sh["w_down7"] == (2048, 8192) and sh["m_down7"] == (2048, 256)
    assert sh["w_head_hi"] == (128256, 2048) and sh["emb"] == (128256, 2048)
    assert sh["s_k"] == (16, 8, 64) and sh["gain"] == (33, 2048)
    assert len([k for k in sh if k.startswith("w_")]) == 16 * 4 + 2


def test_probe_shapes(l1b):
    m, _ = l1b
    assert m.array_shape(m.probe("k_new"), 8) == (8, 16, 8, 64)
    assert m.array_shape(m.probe("sv_new"), 8) == (8, 16, 8)
    assert m.array_shape(m.probe("head_codes"), 8) == (8, 2048)
    assert m.array_shape(m.probe("q_codes"), 8) == (8, 16, 8, 4, 64)
    assert m.array_shape(m.probe("block_in"), 8) == (8, 17, 2048)


def test_no_weights_no_step(l1b):
    _, emu = l1b
    with pytest.raises(NotImplementedError, match="no weights bound"):
        emu.layer(0, None, None, 0)
    with pytest.raises(NotImplementedError):
        emu.head(None)


def test_layout_beats_of_contract_3_6():
    cfg = C.get("l1b")
    assert (cfg.row_beats(2048), cfg.row_beats(8192), cfg.row_beats(2048, True)) == (37, 145, 65)
    # P = 22 (2026-11-28, at most 32 HBM masters: 22 weight + 2 small-buffer + 8 K/V)
    assert cfg.P == 22
    assert cfg.port_beats() == {"qkv": 5180, "o": 3478, "gu": 27565, "down": 13630,
                                "head": 378950, "layer": 49853, "total": 1176598}
    assert cfg.port_beats()["total"] * 32 == 37_651_136
    assert cfg.port_beats()["total"] * 32 * cfg.P == 828_324_992
    assert cfg.KVTAB_STRIDE == 640 and cfg.QKV_ROWS == 3072 and cfg.KV_WORD == 129


def test_toyb_layout_beats():
    cfg = C.get("toy-B")
    assert cfg.port_beats()["total"] == 2368
    assert [cfg.row_beats(d) for d in (64, 128)] == [3, 4] and cfg.row_beats(64, True) == 3
