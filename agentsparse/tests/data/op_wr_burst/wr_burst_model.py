"""Golden model of tests/data/op_wr_burst/op_wr_burst.sv: output frames and the resident
image after a call, and the frame packer."""

from __future__ import annotations

import numpy as np

BB = 32  # the slot's beat (SLOT BEAT_BYTES)


def beats(row: np.ndarray) -> list[bytes]:
    """The data beats a frame writes: beat k is the frame with its last word plus k."""
    row = np.asarray(row, dtype=np.uint8)
    n = int(row[4]) & 31
    out = []
    for k in range(n):
        b = row.copy()
        top = (int(row[BB - 4:BB].view("<u4")[0]) + k) & 0xFFFF_FFFF
        b[BB - 4:BB] = np.frombuffer(np.uint32(top).tobytes(), dtype=np.uint8)
        out.append(b.tobytes())
    return out


def run(x: np.ndarray, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mem = np.array(img, dtype=np.uint8).reshape(-1).copy()
    for row in np.asarray(x, dtype=np.uint8):
        i = int(row[0:4].view("<u4")[0])
        for k, b in enumerate(beats(row)):
            mem[(i + k) * BB:(i + k + 1) * BB] = np.frombuffer(b, dtype=np.uint8)
    return np.asarray(x, dtype=np.uint8).copy(), mem


def golden(x: np.ndarray, img: np.ndarray, **_: object) -> np.ndarray:
    return run(x, img)[0]


def golden_resident(x: np.ndarray, img: np.ndarray, **_: object) -> dict[str, np.ndarray]:
    return {"img": run(x, img)[1]}


def frame(i: int, n: int, gap: int = 0, seed: int = 0) -> np.ndarray:
    """One frame: write ``n`` beats (1..16, not across a 4 KiB page) from beat ``i``,
    ``gap`` idle cycles before each beat; ``seed`` fills the rest."""
    if not 1 <= n <= 16 or (i % 128) + n > 128:
        raise ValueError(f"burst at beat {i}, {n} beats")
    rng = np.random.default_rng(seed)
    row = rng.integers(0, 256, BB, dtype=np.uint8)
    row[0:4] = np.frombuffer(np.uint32(i).tobytes(), dtype=np.uint8)
    row[4] = n
    row[5] = gap
    return row
