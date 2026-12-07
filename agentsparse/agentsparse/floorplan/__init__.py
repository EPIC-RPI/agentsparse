"""``asp floorplan``: an open multi-SLR floorplan for a Vitis link (docs/floorplan.md).

Three steps, each wrapping an open tool or a vendor tool already on the host:

- ``calibrate`` (:mod:`.calibrate`): Vivado reads any routed checkpoint of the target
  (board, shell) and writes the platform model (:mod:`.platform`: per clock region, the
  dynamic region's sites less what the platform's own logic holds there) and the routed
  area of each task of the kernel.
- ``solve`` (:mod:`.solve`): AutoBridge (MIT, external) with the open CBC solver assigns
  every task of a task graph (:mod:`.graph`: from a TAPA work directory, or written by
  hand) to an SLR within the platform model's capacity, and every FIFO a pipeline depth.
- ``apply`` (:mod:`.apply`): rewrites a TAPA top level for that floorplan (relay stations,
  per-SLR reset tree, pipelined control and scalars, kept hierarchy; the helper modules
  of ``rtl/``) and writes the pre-place Tcl that pins every cell to its SLR's pblock.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
RTL_DIR = HERE / "rtl"
TB_DIR = HERE / "tb"
HELPERS = ("asp_fp_reg_stage", "asp_fp_rst_stage", "asp_fp_ctrl_local")
SOURCES = {name: RTL_DIR / f"{name}.sv" for name in HELPERS}


class FloorplanError(RuntimeError):
    """A floorplan step cannot run or its inputs disagree (the message says which)."""
