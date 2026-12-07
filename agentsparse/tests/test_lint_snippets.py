"""A lint audit's table of 25 buggy snippets (tests/fixtures/lint/snippets, each in house style
but for its one bug), re-run through `asp lint` with its tools. The measure of lint on
wrapped tools: before 2026-11-22, 15 of the 25 were caught; now 21.
Rows still empty need a run, not a static check: 18 (data loaded on valid, not on the
transfer), 19 (FIFO overflow) and 20 (LEN+1 beats) are what asp prove and the bound
stream checkers catch; 21 (an unreset flag table read as a condition) is found by random
initial state in simulation only, seed-dependent."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path

SNIP = Path(__file__).parent / "fixtures" / "lint" / "snippets"
pytestmark = pytest.mark.skipif(tool_path("verilator") is None or tool_path("yosys") is None,
                                reason="verilator or yosys not installed")

# snippet -> what lint reports: our rule ids, Verilator warning names (S11)
TABLE = {
    "b01_latch": {"LATCH"}, "b02_case_named": {"CASEINCOMPLETE", "LATCH"},
    "b03_blocking_ff": {"BLKSEQ"}, "b04_multidriven": {"LATCH", "MULTIDRIVEN"},
    "b05_multidriven_inst": {"MULTIDRIVEN"}, "b06_trunc": {"UNUSEDSIGNAL", "WIDTHTRUNC"},
    "b07_lost_carry": {"S13"}, "b08_signed_mix": {"S13"}, "b10_unreg_out": {"S14"},
    "b11_comb_loop": {"UNOPTFLAT"}, "b12_async_reset": {"S5"}, "b14_resetless_ctrl": {"S14"},
    "b15_cdc": {"S2", "S5"}, "b16_valid_on_ready": {"S6"}, "b17_valid_on_ready_inst": {"S6"},
    "b18_data_unstable": set(), "b19_fifo_overflow": set(), "b20_off_by_one": set(),
    "b21_x_hidden": set(), "b22_initial": {"MULTIDRIVEN", "S3"},
    "b23_parallel_case": {"CASEOVERLAP"}, "b24_ram_as_flops": {"S9"}, "b26_wide_mux": {"S9"},
    "b28_undriven": {"UNDRIVEN", "UNUSEDSIGNAL"}, "b29_shift": {"S13"},
}
CHILDREN = {"b05_multidriven_inst": ["b05_child"], "b17_valid_on_ready_inst": ["b17_gate"]}


def hits(name: str) -> set[str]:
    files = [SNIP / f"{n}.sv" for n in [name, *CHILDREN.get(name, [])]]
    out = set()
    for v in lint.lint_files(files).violations:
        if not v.file.endswith(f"{name}.sv"):
            continue
        if v.rule == "S11":
            m = re.match(r"Verilator (\w+)", v.message)
            if m:
                out.add(m.group(1).upper())
        else:
            out.add(v.rule)
    return out


@pytest.mark.parametrize("name", sorted(TABLE))
def test_snippet(name):
    assert hits(name) == TABLE[name]


def test_the_table_is_the_audits_25():
    assert len(TABLE) == 25 and sum(1 for v in TABLE.values() if v) == 21
