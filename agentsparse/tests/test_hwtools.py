import shutil
import textwrap

import pytest

from agentsparse.hwtools import sim, synth
from agentsparse.hwtools.site import tool_path

RESULTS_XML_PASS = """<?xml version="1.0"?>
<testsuites><testsuite name="all" tests="2">
  <testcase classname="tb.mod" name="test_a" time="0.1"/>
  <testcase classname="tb.mod" name="test_b" time="0.2"/>
</testsuite></testsuites>
"""

RESULTS_XML_FAIL = """<?xml version="1.0"?>
<testsuites><testsuite name="all" tests="2">
  <testcase classname="tb.mod" name="test_a" time="0.1"/>
  <testcase classname="tb.mod" name="test_b" time="0.2">
    <failure message="assert 4 == 5"/>
  </testcase>
</testsuite></testsuites>
"""


def test_parse_results_xml(tmp_path):
    good = tmp_path / "pass.xml"
    good.write_text(RESULTS_XML_PASS)
    verdict = sim.parse_results_xml(good)
    assert verdict == {"ok": True, "tests": 2, "passed": 2, "failed": 0, "errored": 0,
                       "failures": []}

    bad = tmp_path / "fail.xml"
    bad.write_text(RESULTS_XML_FAIL)
    verdict = sim.parse_results_xml(bad)
    assert verdict["ok"] is False and verdict["failed"] == 1
    assert verdict["failures"][0]["test"] == "tb.mod.test_b"
    assert "4 == 5" in verdict["failures"][0]["message"]


def test_run_testbench_rejects_missing_makefile(tmp_path):
    verdict = sim.run_testbench(tmp_path)
    assert verdict["ok"] is False and "Makefile" in verdict["error"]


def test_sim_check_shape():
    report = sim.check()
    assert set(report) == {"ok", "verilator", "make", "cocotb-config"}
    for tool in ("verilator", "make", "cocotb-config"):
        assert "path" in report[tool] and "version" in report[tool]


def test_site_tool_path_env_config(tmp_path, monkeypatch):
    from agentsparse.hwtools import site as site_mod

    fake_tool = tmp_path / "mytool"
    fake_tool.write_text("#!/bin/sh\n")
    (tmp_path / "site.json").write_text(
        f'{{"tools": {{"mytool": "{fake_tool}", "ghost": "/nonexistent/bin"}}}}'
    )
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "site.json"))
    site_mod.load_site.cache_clear()
    try:
        assert tool_path("mytool") == str(fake_tool)
        assert tool_path("ghost") is None  # configured but absent: explicit failure
        assert tool_path("sh") == shutil.which("sh")  # unconfigured: PATH fallback
    finally:
        site_mod.load_site.cache_clear()


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not on PATH or in site config")
def test_yosys_stats_on_tiny_module(tmp_path):
    # Mirrors the template convention: a generated `define header + incdir.
    inc = tmp_path / "gen"
    inc.mkdir()
    (inc / "params.svh").write_text("`define CNT_W 8\n")
    src = tmp_path / "counter.sv"
    src.write_text(
        textwrap.dedent(
            """
            `include "params.svh"
            module counter (
                input  logic clk,
                input  logic rst_n,
                output logic [`CNT_W-1:0] count
            );
              always_ff @(posedge clk or negedge rst_n)
                if (!rst_n) count <= '0;
                else count <= count + 1'b1;
            endmodule
            """
        )
    )
    result = synth.yosys_stats([src], "counter", include_dirs=[inc])
    assert result["ok"] is True and result["top"] == "counter"
    assert result["num_cells"] > 0
    assert isinstance(result["cell_counts"], dict) and result["cell_counts"]


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not on PATH or in site config")
def test_yosys_stats_reports_bad_rtl(tmp_path):
    src = tmp_path / "broken.sv"
    src.write_text("module broken(input logic a; endmodule")  # syntax error
    result = synth.yosys_stats([src], "broken")
    assert result["ok"] is False and result["log_tail"]


def test_yosys_stats_missing_source():
    result = synth.yosys_stats(["/nonexistent.sv"], "x")
    assert result["ok"] is False and "missing sources" in result["error"]


def test_subprocess_env_applies_path_prepend_and_env(tmp_path, monkeypatch):
    from agentsparse.hwtools import site as site_mod

    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "sitetool"
    fake.write_text("#!/bin/sh\necho \"sitetool 9.9 $SITE_FLAG\"\n")
    fake.chmod(0o755)
    (tmp_path / "site.json").write_text(
        f'{{"path_prepend": ["{bindir}"], "env": {{"SITE_FLAG": "on"}}}}'
    )
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "site.json"))
    site_mod.load_site.cache_clear()
    try:
        env = site_mod.subprocess_env()
        assert env["PATH"].startswith(str(bindir)) and env["SITE_FLAG"] == "on"
        # Unconfigured tool resolves through the prepended PATH and runs with the env.
        assert tool_path("sitetool") == str(fake)
        from agentsparse.hwtools._probe import probe

        assert probe("sitetool", ["-v"])["version"] == "sitetool 9.9 on"
    finally:
        site_mod.load_site.cache_clear()


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not on PATH or in site config")
def test_yosys_xilinx_estimate_shape(tmp_path):
    src = tmp_path / "counter.sv"
    src.write_text(
        "module counter(input logic clk, input logic rst_n, output logic [7:0] q);\n"
        "  always_ff @(posedge clk or negedge rst_n) if (!rst_n) q <= '0; else q <= q + 1'b1;\n"
        "endmodule\n"
    )
    r = synth.yosys_xilinx([src], "counter")
    assert r["ok"] and r["estimated"] is True and "never quote it as a Vivado" in r["calibration"]
    # yosys maps the increment onto CARRY4 + INV with no LUTs; Vivado would use LUT1s.
    assert r["utilization"]["ff"] == 8 and r["utilization"]["carry"] == 2
    assert r["tools"]["yosys"].startswith("Yosys")
    stats = synth.yosys_stats([src], "counter")
    assert stats["tools"]["yosys"] == r["tools"]["yosys"]
