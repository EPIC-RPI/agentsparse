"""The K/V append as the image's bytes (contract 3.5, "Append", as revised in R1b): the
golden model of `kv_app` and the raw-page format both the packer and the check use.

A raw page of ``T`` tokens at ``HEAD_DIM = D`` is ``[sv: T x u16][keys: T x D int8]
[values: T x D int8]`` (``2T + 2TD`` bytes; 2,080 at T 16, D 64), keys and values two's
complement exactly as the attention unit's ``spa_frame.write_kv_image`` writes a raw page
(K1, the dk-attn boundary review). Tail token
``t`` sits in page ``t // T`` at slot ``t % T``, ``page_addr = tail_base + (t // T) *
RAW_PAGE``. Its append is three writes:

- ``sv``: one whole beat at ``page_addr`` (K1: no byte strobes): the appender's held beat
  of the page with the token's ``sv`` put at bytes ``2 slot``, ``2 slot + 1``; the held
  beat starts at zero on a new page and, for the prompt's partial last page, from the
  ``kvtab`` entry's 32 free bytes (contract 3.5, 3.7 as revised K1);
- keys: ``D / 32`` beats at ``page_addr + 2T + D slot``;
- values: ``D / 32`` beats at ``page_addr + 2T + TD + D slot``.

**The 4 KiB rule (R1b; a review).** A write whose bytes ``[a, a + n)`` contain a 4 KiB
boundary is issued as two bursts cut at that boundary, lower part first. ``tail_base`` is
32-byte aligned, not 4 KiB aligned: with the sink page on (C22) the unit's image has
``tail_base = base(POS) + 2,080``, so ``tail_base mod 4096 = 2,080`` at ``T`` 16, ``D`` 64
(:func:`crossings`). Every write is 32-byte aligned, so the ``sv`` beat never crosses and
only a two-beat key or value write starting at ``a mod 4096 = 4064`` does, as two one-beat
bursts. The append is acknowledged after the write response of every burst (3 or 4 per
token).

Sign-magnitude (``bit 7`` the sign, bits ``6:0`` the magnitude, code 0 as ``0x00``) is the
unit's format for the value planes of *compressed* pages only (its ``F_SIGNMAG``), which
this kernel does not write; :func:`sm_byte` and :func:`sm_code` are kept for that format.
Raw pages (the sink and the tail) hold values in two's complement.
"""

from __future__ import annotations

import numpy as np

BOUNDARY = 4096
BEAT = 32


def sm_byte(code: np.ndarray) -> np.ndarray:
    """Sign-magnitude bytes of int8 codes in [-127, 127]; 0 -> 0x00."""
    c = np.asarray(code, dtype=np.int64)
    if np.any(np.abs(c) > 127):
        raise ValueError("a value code outside [-127, 127]")
    return np.where(c < 0, 0x80 | (-c), c).astype(np.uint8)


def sm_code(byte: np.ndarray) -> np.ndarray:
    """Codes of sign-magnitude bytes (0x80 reads as 0)."""
    b = np.asarray(byte, dtype=np.int64)
    mag = b & 0x7F
    return np.where(b & 0x80, -mag, mag).astype(np.int64)


def split(addr: int, data: bytes, strobe: bytes) -> list[tuple[int, bytes, bytes]]:
    """One write as the bursts the 4 KiB rule makes (lower part first)."""
    end = addr + len(data)
    cut = (addr // BOUNDARY + 1) * BOUNDARY
    if cut >= end:
        return [(addr, data, strobe)]
    k = cut - addr
    return [(addr, data[:k], strobe[:k]), (cut, data[k:], strobe[k:])]


def append_bursts(tail_base: int, t: int, word: np.ndarray, T: int, D: int,
                  held: bytes | None = None) -> list[tuple[int, bytes, bytes]]:
    """The bursts ``(byte address, data, byte strobes)`` of the append of tail token ``t``
    with its word ``[sv, k[0..D), v[0..D)]``. ``held``: the appender's held ``sv`` beat of
    the token's page before this append (32 bytes; zeros when ``None`` or on a new page).
    Every strobe is set (K1). The beat written is the new held beat (:func:`held_after`)."""
    if tail_base % BEAT:
        raise ValueError("tail_base must be 32-byte aligned")
    if D % BEAT:
        raise ValueError("HEAD_DIM must be a multiple of 32 bytes for whole-beat writes")
    w = np.asarray(word, dtype=np.int64)
    sv, kc, vc = int(w[0]), w[1:1 + D], w[1 + D:1 + 2 * D]
    page, slot = divmod(t, T)
    pa = tail_base + page * (2 * T + 2 * T * D)
    sv_beat = bytearray(held_after(held, slot, sv))
    sv_strb = bytes([1]) * BEAT
    keys = np.asarray(kc, dtype=np.int64).astype(np.int8).tobytes()
    vals = np.asarray(vc, dtype=np.int64).astype(np.int8).tobytes()     # two's complement
    full = bytes([1]) * D
    out = [(pa, bytes(sv_beat), bytes(sv_strb))]
    out += split(pa + 2 * T + D * slot, keys, full)
    out += split(pa + 2 * T + T * D + D * slot, vals, full)
    return out


def token_fits(tail_base: int, t: int, T: int, D: int, kv_bytes: int) -> bool:
    """Whether tail token ``t``'s append lies inside the port buffer: its whole page,
    ``page_addr + RAW_PAGE <= kv_bytes``, checked by ``kv_app`` before any burst, so that a
    token is written whole or not at all (a bound per burst would let the ``sv`` beat land
    and the values not: ``kv_bytes`` is a whole number of 4 KiB blocks, not of pages)."""
    raw = 2 * T + 2 * T * D
    return tail_base + (t // T) * raw + raw <= kv_bytes


def held_after(held: bytes | None, slot: int, sv: int) -> bytes:
    """The held ``sv`` beat after the token at ``slot`` puts its ``sv`` in it (a new page,
    slot 0, starts from zeros)."""
    beat = bytearray(BEAT) if held is None or slot == 0 else bytearray(held)
    beat[2 * slot:2 * slot + 2] = int(sv).to_bytes(2, "little")
    return bytes(beat)


def prompt_seed(history: np.ndarray, T: int) -> bytes:
    """The ``kvtab`` seed of the held beat: the ``sv`` beat of the prompt's partial last
    tail page (zeros when the prompt fills its last page, or is empty)."""
    n = len(history)
    beat = bytearray(BEAT)
    if n % T:
        for t in range(n - n % T, n):
            beat[2 * (t % T):2 * (t % T) + 2] = int(history[t][0]).to_bytes(2, "little")
    return bytes(beat)


def write(image: bytearray, bursts: list[tuple[int, bytes, bytes]]) -> None:
    """Apply bursts to an image (bytes with strobe 0 untouched); a burst that crosses a
    4 KiB boundary is refused (an AXI rule the memory model keeps)."""
    for addr, data, strb in bursts:
        if addr // BOUNDARY != (addr + len(data) - 1) // BOUNDARY:
            raise ValueError(f"status 5: a write burst at {addr} crosses a 4 KiB boundary")
        for i, (b, s) in enumerate(zip(data, strb, strict=True)):
            if s:
                image[addr + i] = b


def pack_tail(history: np.ndarray, T: int, D: int, capacity: int,
              tail_base: int = 0) -> bytearray:
    """The raw-page tail of one (layer, KV head) holding ``history`` (``[n, 1 + 2D]``
    words), room for ``capacity`` tokens (the packer's image), appended at ``tail_base``
    (the 4 KiB rule depends on it) and returned from ``tail_base`` on."""
    pages = -(-capacity // T)
    img = bytearray(tail_base + pages * (2 * T + 2 * T * D))
    held = None
    for t, word in enumerate(np.asarray(history)):
        write(img, append_bursts(tail_base, t, word, T, D, held))
        held = held_after(held, t % T, int(word[0]))
    return img[tail_base:]


def crossings(tail_base: int, T: int, D: int, n: int) -> list[tuple[int, str, int]]:
    """``(tail token, "keys" or "values", write address)`` of the first ``n`` tail tokens'
    writes that the 4 KiB rule splits."""
    raw = 2 * T + 2 * T * D
    out = []
    for t in range(n):
        page, slot = divmod(t, T)
        pa = tail_base + page * raw
        for what, a in (("keys", pa + 2 * T + D * slot), ("values", pa + 2 * T + T * D + D * slot)):
            if a // BOUNDARY != (a + D - 1) // BOUNDARY:
                out.append((t, what, a))
    return out


def read_tail(image: bytes, n: int, T: int, D: int) -> np.ndarray:
    """The words ``[n, 1 + 2D]`` (int32) of the first ``n`` tail tokens of an image."""
    raw = 2 * T + 2 * T * D
    buf = np.frombuffer(bytes(image), dtype=np.uint8)
    out = np.zeros((n, 1 + 2 * D), dtype=np.int32)
    for t in range(n):
        page, slot = divmod(t, T)
        pa = page * raw
        out[t, 0] = int(buf[pa + 2 * slot]) | (int(buf[pa + 2 * slot + 1]) << 8)
        k0 = pa + 2 * T + D * slot
        out[t, 1:1 + D] = buf[k0:k0 + D].view(np.int8)
        v0 = pa + 2 * T + T * D + D * slot
        out[t, 1 + D:] = buf[v0:v0 + D].view(np.int8)
    return out


__all__ = ["BOUNDARY", "append_bursts", "crossings", "token_fits", "held_after", "pack_tail", "prompt_seed", "read_tail",
           "sm_byte", "sm_code", "split", "write"]
