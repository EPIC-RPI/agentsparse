#!/usr/bin/env python3
"""Set TAPA's memory adapters' buffer depth and address width in a generated top.

TAPA 0.1.20250815 instantiates one `async_mmap` per master in `hdl/<top>.v`. It passes
`DataWidth`, `AddrWidth` (always 64), the wait time and the burst length, and no
`BufferSize`, so every adapter takes `async_mmap.v`'s default of 32. `tapa compile` has no
option for either. This script rewrites the parameter list of every `async_mmap` instance
in place (a project note, items 2 and 3):

- `BufferSize` B (and `BufferSizeLog` = ceil(log2 B)): the depth of each of the adapter's
  address and data FIFOs.
- `AddrWidth` A: the width of the adapter's address FIFOs and burst logic. The task's
  64-bit address is cut to A bits at the port, and the AXI side is zero-padded back to 64
  bits (`AxiSideAddrWidth`). This is only correct while every buffer address the host
  passes is below 2^A bytes: U280's HBM is 8 GiB at address 0, so A = 34 holds.

Run it on a work directory after `tapa compile` and before `asp export pack` (which packs
`hdl/`), and again on the work directory `asp floorplan apply` writes. Idempotent.

    python link/mmap_params.py WORK [--top dk_top] [--buffer 26] [--addr 34]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path


def patch(text: str, buf: int | None, addr: int | None) -> tuple[str, int]:
    n = 0

    def one(m: re.Match) -> str:
        nonlocal n
        params = m.group(1)
        if addr is not None:
            params, k = re.subn(r"\.AddrWidth\(\d+\)", f".AddrWidth({addr})", params)
            if k != 1:
                raise SystemExit("an async_mmap instance without exactly one AddrWidth")
        params = re.sub(r",\s*\.BufferSize(?:Log)?\(\d+\)", "", params)
        if buf is not None:
            lg = max(1, math.ceil(math.log2(buf)))
            params = params.rstrip() + f",\n  .BufferSize({buf}),\n  .BufferSizeLog({lg})\n"
        n += 1
        return f"async_mmap\n#({params})"

    out = re.sub(r"async_mmap\s*#\((.*?)\)(?=\s*\w+__m_axi\b)", one, text, flags=re.S)
    return out, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("--top", default="dk_top")
    ap.add_argument("--buffer", type=int, help="BufferSize (async_mmap's default 32)")
    ap.add_argument("--addr", type=int, help="AddrWidth (TAPA writes 64)")
    a = ap.parse_args()
    if a.buffer is not None and a.buffer < 2:
        raise SystemExit("--buffer below 2")
    if a.addr is not None and not 33 <= a.addr <= 64:
        raise SystemExit("--addr outside 33..64 (U280 HBM is 8 GiB)")
    f = a.work / "hdl" / f"{a.top}.v"
    text, n = patch(f.read_text(), a.buffer, a.addr)
    if n == 0:
        raise SystemExit(f"no async_mmap instance in {f}")
    f.write_text(text)
    print(f"mmap_params: {n} async_mmap instance(s) in {f}: BufferSize "
          f"{a.buffer or 'default 32'}, AddrWidth {a.addr or 'as TAPA wrote it'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
