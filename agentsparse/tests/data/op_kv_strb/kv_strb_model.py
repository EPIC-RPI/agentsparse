"""Golden model of tests/data/op_kv_strb/op_kv_strb.sv (and of op_kv_append, which
never masks): output frames and the resident image after a call, and the frame packer."""

from __future__ import annotations

import numpy as np

BB = 32  # the slot's beat (SLOT BEAT_BYTES)
FULL = (1 << BB) - 1


def run(x: np.ndarray, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outputs and the image after ``x``'s frames, in order."""
    mem = np.array(img, dtype=np.uint8).reshape(-1).copy()
    out = []
    for row in np.asarray(x, dtype=np.uint8):
        rd, masked = row[0] & 1, (row[0] >> 1) & 1
        i, n = int(row[4:8].view("<u4")[0]), int(row[8]) & 31
        if not rd:
            strb = int(row[12:16].view("<u4")[0]) if masked else FULL
            for b in range(BB):
                if strb >> b & 1:
                    mem[i * BB + b] = row[BB + b]
            out.append(row[BB:2 * BB].copy())
        else:
            s = np.zeros(BB // 4, dtype=np.uint32)
            for b in range(n):
                s += mem[(i + b) * BB:(i + b + 1) * BB].view("<u4")
            out.append(s.view(np.uint8))
    return np.stack(out), mem


def golden(x: np.ndarray, img: np.ndarray, **_: object) -> np.ndarray:
    return run(x, img)[0]


def golden_resident(x: np.ndarray, img: np.ndarray, **_: object) -> dict[str, np.ndarray]:
    return {"img": run(x, img)[1]}


def frame(op: int, i: int, n: int = 1, data: bytes = b"", strb: int | None = None
          ) -> np.ndarray:
    """One frame: ``op`` 0 append (``strb``: masked), 1 read ``n`` beats from beat ``i``."""
    row = np.zeros(2 * BB, dtype=np.uint8)
    row[0] = op | (2 if strb is not None else 0)
    row[4:8] = np.frombuffer(np.uint32(i).tobytes(), dtype=np.uint8)
    row[8] = n
    if strb is not None:
        row[12:16] = np.frombuffer(np.uint32(strb).tobytes(), dtype=np.uint8)
    row[BB:BB + len(data)] = np.frombuffer(data, dtype=np.uint8)
    return row
