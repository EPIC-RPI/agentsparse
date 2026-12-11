#!/usr/bin/env python3
"""The v++ connectivity file of a kernel link: one compute unit `dk_top_1` and the kernel
study's HBM-only memory map (model/dk_pack.py::link_lines at the pin: no DDR master;
contract 2.1 as revised 2026-11-27). Nothing is retyped here.

  link/link_ini.py CONFIG [PLATFORM] > link.ini      (CONFIG: toy-D | l1b)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
import dk_config  # noqa: E402
import dk_pack  # noqa: E402

cfg = dk_config.get(sys.argv[1])
platform = sys.argv[2] if len(sys.argv) > 2 else "xilinx_u280_gen3x16_xdma_1_202211_1"
lines = dk_pack.link_lines(cfg)
assert all(":HBM[" in ln for ln in lines), "a master off HBM"
# the platform's HBM subsystem gives a kernel 32 master ports (port 0 of its 33 is the
# platform's); a master on a shared pseudo-channel still takes one (links of 37 and of 33
# masters were refused in the block design, 2026-11-27/28)
if len(lines) > 32:
    sys.exit(f"{len(lines)} masters: the HBM subsystem gives a kernel 32 (no file written)")
print(f"platform={platform}\n\n[connectivity]\nnk=dk_top:1:dk_top_1")
print("\n".join(lines))
