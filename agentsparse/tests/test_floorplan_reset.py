"""How long a reset must be for a detached task outside the control SLR (2026-11-27, a
review of the detached form): its start is TAPA's held FSM register through apply's
stage registers, which have no reset of their own. A Verilator bench of the wiring apply
writes (``tests/data/floorplan/detached_reset_tb.sv``, the helper modules as apply ships
them): after a run, a second reset must leave no start behind. Under the SLR
tree a reset of 2 cycles or more flushes it and one of 1 does not; under the task
tree (the FSM behind two registers) 3 cycles or more do and 1 or 2 do not. The
reviewer's first bench read 3 for the SLR tree; its counter was written from two
blocks (a race). apply's checklist states the minimum for the tree it wrote."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from agentsparse.floorplan import apply as ap
from agentsparse.hwtools.site import tool_path

VERILATOR = tool_path("verilator")
TB = Path(__file__).parent / "data" / "floorplan" / "detached_reset_tb.sv"
pytestmark = [pytest.mark.eda,
              pytest.mark.skipif(VERILATOR is None, reason="verilator not installed")]


def _run(tmp_path: Path, task_tree: int, rst2: int) -> tuple[int, int, int]:
    d = tmp_path / f"t{task_tree}_{rst2}"
    srcs = [str(ap.SOURCES[n]) for n in ("asp_fp_rst_stage", "asp_fp_reg_stage")]
    b = subprocess.run([VERILATOR, "--binary", "--timing", "-Wno-fatal", "-Wno-lint",
                        "-Wno-style", f"-DTASKTREE={task_tree}", f"-DRST2={rst2}",
                        "--top-module", "tb", "-Mdir", str(d), "-o", "tbx", str(TB), *srcs],
                       capture_output=True, text=True, timeout=600)
    assert b.returncode == 0, b.stderr[-2000:]
    out = subprocess.run([str(d / "tbx")], capture_output=True, text=True, timeout=60).stdout
    first = re.search(r"FIRST seen=(\d+) in_rst=(\d+)", out)
    second = re.search(r"SECOND seen=(\d+) in_rst=(\d+)", out)
    assert first and second, out
    # the start seen while in reset during the power-up reset (during the second reset the
    # task is in reset while the old start drains from the stages: harmless)
    return int(first.group(1)), int(second.group(1)), int(first.group(2))


@pytest.mark.parametrize("tree", ["slr", "task"])
@pytest.mark.parametrize("rst2", [1, 2, 3, 4, 8])
def test_a_reset_of_the_stated_length_flushes_the_held_start(tmp_path, tree, rst2):
    first, again, in_rst = _run(tmp_path, int(tree == "task"), rst2)
    assert first > 0 and in_rst == 0  # the run started; never a start in the power-up reset
    if rst2 >= ap.DETACHED_MIN_RESET[tree]:
        assert again == 0, f"{tree} tree: a {rst2}-cycle reset left the held start behind"
    else:
        assert again > 0  # the limit the checklist states: a shorter reset keeps the start
