#!/usr/bin/env python3
"""The pre-link gate's call: the l1b kernel's refused call (kv_cap 16 < pos0 + 1, status 1
before the first step) as a call.txt for the TAPA host (sim/tapa/host_l1b.cpp), written into
OUT with every buffer it names. link/link_1b.sh co-simulates the floorplanned .xo on it
(the diagnostic bench must report 20 commands and the kernel finished).

    python link/refused_call.py OUT

The call is the one the N2 link's gate ran (link/link_1b_n2/refused/call.txt.in, its
argument order and scalars unchanged), with two differences in buffer contents, neither read
by a refused call: the eight K/V images are zeros here (the original pointed at an older card
image set's dense16 K/V), and the weight, sba and tiny buffers are 4 KiB of zeros as before.
sbb holds the original's first 256 bytes (link_1b_n2/refused/sbb_head.bin), zeros after.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "link_1b_n2" / "refused"
KV_BYTES = 131072          # scalar kv_bytes_* of the call
SBB_BYTES = 16785408       # the original sbb.bin's size


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).resolve()
    (out / "buf").mkdir(parents=True, exist_ok=True)
    (out / "tiny.bin").write_bytes(bytes(4096))
    head = (SRC / "sbb_head.bin").read_bytes()
    (out / "sbb.bin").write_bytes(head + bytes(SBB_BYTES - len(head)))
    for j in range(8):
        (out / f"kv_{j}.bin").write_bytes(bytes(KV_BYTES))
    text = (SRC / "call.txt.in").read_text().replace("@OUT@", str(out))
    (out / "call.txt").write_text(text)
    print(f"refused call: {out / 'call.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
