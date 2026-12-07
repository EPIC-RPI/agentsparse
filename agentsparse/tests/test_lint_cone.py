"""S6 across the hierarchy (lint/cone.py, yosys read_slang): the escapes of a lint audit that
the name-level graph missed or misreported."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path

SNIP = Path(__file__).parent / "fixtures" / "lint" / "snippets"
pytestmark = pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")


def _s6(*names: str) -> list[tuple[str, int, str]]:
    rep = lint.lint_files([SNIP / f"{n}.sv" for n in names])
    assert not [n for n in rep.notes if "S6 (hierarchy) not checked" in n], rep.notes
    return [(Path(v.file).stem, v.line, v.message) for v in rep.violations if v.rule == "S6"]


def test_valid_gated_by_ready_through_a_child_escape_e2():
    hits = _s6("b17_valid_on_ready_inst", "b17_gate")
    assert [(f, ln) for f, ln, _ in hits] == [("b17_valid_on_ready_inst", 16)]
    assert "through u_gate" in hits[0][2] and "`out_valid` depends" in hits[0][2]


def test_valid_gated_by_ready_in_the_module():
    assert [(f, ln) for f, ln, _ in _s6("b16_valid_on_ready")] == [("b16_valid_on_ready", 16)]


def test_payload_gated_by_ready_escape_e1():
    hits = _s6("e1_quiet_bus")
    assert [(f, ln) for f, ln, _ in hits] == [("e1_quiet_bus", 19)]
    assert "payload changes with ready" in hits[0][2]


def test_axi_stream_names():
    hits = _s6("h8_axis")
    assert len(hits) == 1 and "`m_axis_tvalid` depends combinationally on `m_axis_tready`" \
        in hits[0][2]


def test_no_false_report_on_a_bit_of_a_shared_vector():
    """pair[0] = out_ready; pair[1] = valid_q; out_valid = pair[1]: no path (the name-level
    graph reported one)."""
    assert _s6("h7_bitfalsepos") == []


def test_correct_stage_is_clean():
    assert _s6("b14_resetless_ctrl", "b18_data_unstable") == []


# -- S15: asynchronous reset pins of vendored cells ---------------------------------------------

S15_FIX = Path(__file__).parent / "fixtures" / "lint"


def _s15(paths) -> list[str]:
    rep = lint.lint_files(paths)
    assert not [n for n in rep.notes if "not checked for" in n and "S6" in n], rep.notes
    return [v.message for v in rep.violations if v.rule in ("S14", "S15")]


def test_registered_reset_through_the_bridge_passes():
    """The soft reset gated before asp_rst_bridge's flop: S15 clean, and S14 counts the
    vendored spill register's asynchronous reset as a reset."""
    assert _s15([S15_FIX / "good_S15"]) == []


def test_reset_gated_combinationally_is_s15():
    hits = _s15([S15_FIX / "bad_S15"])
    assert len(hits) == 1 and "combinational logic (of rst_n, soft_reset)" in hits[0]


def test_an_input_reset_must_be_declared_registered(tmp_path):
    good = (S15_FIX / "good_S15" / "soft_registered.sv").read_text()
    body = good[good.index("\nmodule ") + 1:]
    port = "    input  logic         {},\n"
    body = (body.replace("soft_registered", "takes_rst")
            .replace(port.format("soft_reset"), port.format("rst_ni")))
    body = body[:body.index("  logic gated_rst_n")] + body[body.index("  spill_register"):]
    body = body.replace(".rst_ni (cell_rst_n)", ".rst_ni (rst_ni)")
    head = ("// Module:     takes_rst\n// Function:   Fixture.\n"
            "// Golden:     model/fixture.py::takes_rst\n// Latency:    1 cycle\n"
            "// Interfaces: in [stream]: in_valid, in_ready, in_data;\n"
            "//             out [stream]: out_valid, out_ready, out_data;\n"
            "//             reset [level]: rst_ni{note}\n// Parameters: none\n\n")
    path = tmp_path / "takes_rst.sv"
    path.write_text(head.format(note="") + body)
    hits = _s15([path])
    assert len(hits) == 1 and "input `rst_ni`, which the header does not declare" in hits[0]
    path.write_text(head.format(note=" (registered: the shell's asp_rst_bridge)") + body)
    assert _s15([path]) == []
