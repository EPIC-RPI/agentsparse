#!/usr/bin/env python3
"""The status block of a card call, as words: read from the call's sbb read-back
(buf/sbb.bin, 64-bit little-endian words at byte 16 MiB, kernel contract 3.9; 137 words at
l1b), written as `index value` lines. Kept with the evidence so that every number in
numbers.csv is recomputed from committed files (the read-backs themselves are tens of MB).

    python evidence/dump_stat.py CALL_DIR OUT_FILE
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

OFFSET = 16 * 1024 * 1024
WORDS = 137


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    raw = (Path(sys.argv[1]) / "buf" / "sbb.bin").read_bytes()[OFFSET:OFFSET + 8 * WORDS]
    words = struct.unpack(f"<{WORDS}Q", raw)
    Path(sys.argv[2]).write_text("".join(f"{i} {w}\n" for i, w in enumerate(words)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
