"""The harness RTL library. asp_width after the lane-loop rewrite of its packing write (a
variable part-select made yosys' Xilinx flow build a shifter: 4,097 LUT for 256 -> 512) is
bit-identical to the version before it: both side by side on random inputs, resets
included, at packing, serialising, equal and non-power-of-two shapes; every output compared
in every cycle. And the library headers use the interface group grammar."""

from pathlib import Path

import pytest

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.hwtools.site import tool_path
from agentsparse.hwtools.synth import yosys_xilinx

AVAILABLE, WHY = cocotb_run.available()
pytestmark = pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
FIX = Path(__file__).parent / "fixtures" / "width_equiv"


@pytest.mark.parametrize("widths", [(256, 512), (8, 24), (32, 256), (512, 64), (24, 8),
                                    (16, 16)], ids=lambda w: f"{w[0]}to{w[1]}")
def test_rewritten_asp_width_matches_the_reference(widths, tmp_path):
    in_w, out_w = widths
    out = cocotb_run.run(top="width_equiv",
                         sources=[lib.SOURCES["asp_width"], FIX / "asp_width_ref.sv",
                                  FIX / "width_equiv.sv"],
                         test_module="test_width_equiv", test_dir=FIX, build_dir=tmp_path,
                         parameters={"IN_W": in_w, "OUT_W": out_w},
                         env={"ASP_CYCLES": "20000", "ASP_SEED": str(in_w * 1000 + out_w)},
                         properties=False)  # random inputs on purpose: no stream contract
    assert out["ok"], out.get("log_tail") or out.get("error")


YOSYS = tool_path("yosys")


@pytest.mark.skipif(YOSYS is None, reason="yosys not installed")
def test_yosys_estimate_of_the_256_to_512_packer(tmp_path):
    """yosys synth_xilinx of asp_width 256 -> 512: 4,097 LUT with the variable part-select
    write, 517 with the lane loop (Vivado: 258 LUT routed). The bound catches a return of
    the shifter."""
    top = tmp_path / "w.sv"
    top.write_text((FIX / "width_equiv.sv").read_text().split("  asp_width_ref")[0]
                   .replace("module width_equiv", "module w_pack") + "endmodule\n")
    r = yosys_xilinx([lib.SOURCES["asp_width"], top], "w_pack")
    assert r["ok"], r.get("log_tail")
    assert r["utilization"]["ff"] == 771 and r["utilization"]["lut"] < 1000, r["utilization"]


def test_library_headers_use_the_interface_group_grammar():
    """The library modules agents copy from write `Interfaces:` as port groups
    (hardware-style.md S2), not the deprecated free prose (asp_fifo did)."""
    from agentsparse.lint import core

    report = core.lint_files([str(Path(lib.SOURCES["asp_fifo"]).parent)], run_tools=False)
    assert report.ok, [v.format() for v in report.violations]
    assert not [n for n in report.notes if "deprecated" in n], report.notes
