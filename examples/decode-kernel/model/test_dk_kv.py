"""The K/V append as image bytes (contract 3.5 as revised in R1b; a review and
S4(e)): the 4 KiB split rule, its first crossing address, two's-complement value bytes and
the sv byte strobes, the emulator's golden `dk_kv` against the stand-in's own appender."""

from __future__ import annotations

import numpy as np
import pytest

import dk_kv as K
import dk_standin as S

T, D = 16, 64
RAW = 2 * T + 2 * T * D


def test_raw_page_is_2080_bytes():
    assert RAW == 2080


def test_no_burst_crosses_4k_and_the_crossings_counted():
    """Every tail token of 65,536 (the CTX_MAX tail): no burst crosses a 4 KiB boundary;
    the writes that would have are split into two one-beat bursts."""
    word = np.zeros(1 + 2 * D, dtype=np.int64)
    split_tokens, first = 0, None
    for t in range(65536):
        b = K.append_bursts(0, t, word, T, D)
        for addr, data, _ in b:
            assert addr // 4096 == (addr + len(data) - 1) // 4096
        if len(b) == 4:
            split_tokens += 1
            first = t if first is None else first
        assert len(b) in (3, 4)
    assert first == 1039
    assert split_tokens == 1024


def test_first_crossing_address():
    word = np.arange(1 + 2 * D) - 60
    word[0] = 12345
    b = K.append_bursts(0, 1039, word, T, D)
    page, slot = divmod(1039, T)
    assert (page, slot) == (64, 15)
    assert 64 * RAW + 32 + 1024 + 15 * 64 == 135136 == 33 * 4096 - 32
    assert [(a, len(d)) for a, d, _ in b] == [(133120, 32), (133120 + 32 + 960, 64),
                                             (135136, 32), (135168, 32)]


def _kvtab(prompt: np.ndarray) -> bytes:
    """One kvtab entry (640 bytes at HEAD_DIM 64) whose free bytes seed the held beat."""
    ent = bytearray(640)
    ent[96 + 8 * D:96 + 8 * D + 32] = K.prompt_seed(prompt, T)
    return bytes(ent)


def _state(n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.zeros((n, 1 + 2 * D), dtype=np.int32)
    w[:, 0] = rng.integers(1, 65536, n)
    w[:, 1:] = rng.integers(-127, 128, (n, 2 * D))
    return w


def test_stand_in_appender_equals_the_golden_bytes_at_the_first_crossing():
    """Pack-level: a constructed 1,039-token tail, then token 1,039 appended by the
    emulator's golden bursts and by the stand-in's appender: equal image bytes, equal
    words read back, four bursts."""
    hist = _state(1041)
    golden = K.pack_tail(hist[:1039], T, D, 1041)
    K.write(golden, K.append_bursts(0, 1039, hist[1039], T, D, K.prompt_seed(hist[:1039], T)))

    class Cfg:
        L, N_KV, T, HEAD_DIM, KVTAB_STRIDE = 1, 1, 16, 64, 640

    images = {"kv0_0": bytes(K.pack_tail(hist[:1039], T, D, 1041)), "kvtab": _kvtab(hist[:1039])}
    kv = S.ImageKV(images, Cfg, 1039, S.Defects())
    kv.append(0, [list(map(int, hist[1039]))])
    assert kv.bursts == 4
    assert bytes(kv.img[(0, 0)]) == bytes(golden)
    assert kv.readback(0, 1039)[0] == list(map(int, hist[1039]))
    assert (K.read_tail(golden, 1040, T, D) == hist[:1040]).all()


def test_unsplit_append_is_refused_at_the_first_crossing():
    class Cfg:
        L, N_KV, T, HEAD_DIM, KVTAB_STRIDE = 1, 1, 16, 64, 640

    hist = _state(1040)
    images = {"kv0_0": bytes(K.pack_tail(hist[:1039], T, D, 1040)), "kvtab": _kvtab(hist[:1039])}
    kv = S.ImageKV(images, Cfg, 1039, S.Defects(no_split=True))
    with pytest.raises(RuntimeError, match="status 5.*135136.*crosses"):
        kv.append(0, [list(map(int, hist[1039]))])


def test_raw_page_values_are_twos_complement():
    """K1: the tail's value bytes are int8 two's complement, as the unit reads a raw page."""
    w = np.zeros(1 + 2 * D, dtype=np.int64)
    w[1 + D:1 + D + 3] = [-5, 0, -127]
    img = bytearray(RAW)
    K.write(img, K.append_bursts(0, 0, w, T, D))
    v0 = 2 * T + T * D
    assert list(img[v0:v0 + 3]) == [0xFB, 0x00, 0x81]
    assert list(K.read_tail(img, 1, T, D)[0, 1 + D:1 + D + 3]) == [-5, 0, -127]


def test_sign_magnitude_bytes():
    """The compressed planes' format (the unit's F_SIGNMAG), kept but not written here."""
    assert list(K.sm_byte(np.array([0, 5, -5, 127, -127]))) == [0x00, 0x05, 0x85, 0x7F, 0xFF]
    assert list(K.sm_code(np.array([0x00, 0x80, 0x85, 0xFF]))) == [0, 0, -5, -127]
    with pytest.raises(ValueError):
        K.sm_byte(np.array([-128]))


def test_sv_beat_is_whole_and_held():
    """K1 (C27/N5 fallback): every write has full strobes; the held beat keeps the page's
    earlier slots, and a new page starts from zeros."""
    img = bytearray(RAW * 2)
    a = np.zeros(1 + 2 * D, dtype=np.int64)
    a[0] = 0x1234
    b = a.copy()
    b[0] = 0xABCD
    held = None
    for t, w in ((0, a), (1, b)):
        bursts = K.append_bursts(0, t, w, T, D, held)
        assert all(all(x == 1 for x in strb) for _, _, strb in bursts)
        K.write(img, bursts)
        held = K.held_after(held, t, int(w[0]))
    assert img[0:4] == bytes([0x34, 0x12, 0xCD, 0xAB])
    K.write(img, K.append_bursts(0, 16, a, T, D, held))          # page 1, slot 0
    assert img[RAW:RAW + 4] == bytes([0x34, 0x12, 0, 0]) and img[0:4] == bytes([0x34, 0x12, 0xCD, 0xAB])


def test_prompt_seed_is_the_partial_last_page():
    h = np.zeros((18, 1 + 2 * D), dtype=np.int64)
    h[:, 0] = np.arange(18) + 100
    seed = K.prompt_seed(h, T)
    assert int.from_bytes(seed[0:2], "little") == 116 and int.from_bytes(seed[2:4], "little") == 117
    assert not any(seed[4:])
    assert K.prompt_seed(h[:16], T) == bytes(32)


def test_an_append_is_bounded_whole_not_per_burst():
    """A bound per burst would write part of a token past ``kv_bytes`` at the last layer's
    image (the sv beat in, the values out); the bound on the token's page (``token_fits``,
    ``kv_app``'s check before any burst) is whole or nothing."""
    import dk_config as C
    import dk_pack

    cfg = C.get("toy-D")
    stride = dk_pack.kv_img_stride(cfg, 29)
    kvb, base = cfg.L * stride, (cfg.L - 1) * stride
    partial = []
    for t in range(0, (stride // cfg.RAW_PAGE + 2) * 16):
        b = K.append_bursts(base, t, np.zeros(1 + 2 * 64, np.int64), 16, 64)
        inside = [a + len(d) <= kvb for a, d, _ in b]
        if any(inside) and not all(inside):
            partial.append(t)
        if K.token_fits(base, t, 16, 64, kvb):
            assert all(inside)
    assert partial                      # the per-burst bound is not enough
