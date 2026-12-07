"""The harness RTL parses and elaborates in yosys (the ASAP7 flow's front end), not only in
Verilator and Vivado: yosys 0.65 rejects some SystemVerilog both others accept (an
assignment pattern ``'{default: '0}`` stopped ``asp asic`` on mp_control). Every yosys the
site configures (``yosys``, ``yosys_asic``) is tried; skipped when none is installed."""

from __future__ import annotations

import subprocess

import pytest

from agentsparse.harness import lib
from agentsparse.harness.memory_path import kernel
from agentsparse.harness.memory_path.model import config
from agentsparse.hwtools.site import tool_path

YOSYS = sorted({p for p in (tool_path("yosys"), tool_path("yosys_asic")) if p})
pytestmark = pytest.mark.skipif(not YOSYS, reason="yosys not installed")
TOPS = ("mp_control", "mp_datapath", "mp_unit_select", "mp_passthrough", "mp_index_gather",
        "mp_zip2", "mp_dup")


def _yosys(binary: str, script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([binary, "-q", "-p", script], capture_output=True, text=True,
                          timeout=300)


def _sources() -> str:
    """Our own sources, and the vendored cells they use as black boxes (``-lib``): the
    test is about yosys' own parser on our RTL (the ASIC flows read the cells through
    slang, ``asic.design.elaborate_vendored``)."""
    rtl = sorted(kernel.RTL_DIR.glob("*.sv"))
    # asp_fx_stream wraps a fable5_llm cell with a `parameter string` (its ROM file), which
    # yosys' own parser rejects in the cell and the wrapper alike; a design holding one is
    # read through slang (hwtools.synth.yosys_reads), so it is left out of this parser test
    own = [s for s in lib.SOURCES.values()
           if not any("fable5_llm" in p.parts for p in lib.used_by([s]))] + rtl
    cells = [s for s in lib.used_by(own) if lib.is_vendored(s)]
    lib_reads = "".join(f"read_verilog -sv -lib {s}; " for s in cells)
    return lib_reads + "read_verilog -sv {inc} " + " ".join(str(s) for s in own)


@pytest.mark.parametrize("binary", YOSYS)
def test_harness_rtl_parses_and_elaborates_in_yosys(binary):
    inc = kernel.RTL_DIR / "gen"
    for top in TOPS:
        out = _yosys(binary, _sources().format(inc=f"-I {inc}")
                     + f"; hierarchy -check -top {top}; proc")
        assert out.returncode == 0, f"{binary} on {top}:\n{out.stderr[-2000:]}"


@pytest.mark.parametrize("binary", YOSYS)
def test_generated_wide_kernel_elaborates_in_yosys(binary, tmp_path):
    units = ["mp_passthrough", "mp_index_gather", "mp_zip2", "mp_dup"]
    gen = kernel.write_build(tmp_path, "mp_krnl", units, {"OUT_BEATS": 2})
    assert config.params({"OUT_BEATS": 2})["OUT_W"] == 512
    out = _yosys(binary, _sources().format(inc=f"-I {gen['include_dir']}")
                 + f" {gen['top_file']}; hierarchy -check -top mp_krnl")
    assert out.returncode == 0, out.stderr[-2000:]
