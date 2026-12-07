"""A cocotb bench that broke on an error of its own compared nothing, so it never catches a
declared negative control (results contract, "Declared negative controls").

Found 2026-12-02: an rtl study's bench whose only test could not
open its vectors file recorded ``bit_exact`` false with ``tests`` 1, and the control read
"caught at 1 of 1 point(s)". cocotb's results.xml names each failure's exception type: an
assertion (a failed check), a protocol checker's error (an ``AssertionError``) or a
simulation timeout is a check's failure; any other exception (a file it could not open, a
name error, an import of the golden model) is a bench error."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_guide import make_study

from agentsparse import results
from agentsparse.hwtools import sim as hw_sim
from agentsparse.hwtools.site import tool_path
from agentsparse.results import controls

needs_sim = pytest.mark.skipif(not tool_path("verilator"),
                               reason="simulator absent: verilator not found")

XML = """<?xml version='1.0' encoding='utf-8'?>
<testsuites name="cocotb tests"><testsuite name="t" tests="{n}">{cases}</testsuite></testsuites>
"""


def _xml(tmp_path: Path, *types: str | None, tag: str = "failure") -> Path:
    cases = "".join(
        f'<testcase classname="t" name="c{i}">'
        + ("" if t is None else f'<{tag} message="m{i}" type="{t}">tb</{tag}>')
        + "</testcase>" for i, t in enumerate(types))
    p = tmp_path / "results.xml"
    p.write_text(XML.format(n=len(types), cases=cases))
    return p


def test_the_results_file_tells_a_bench_error_from_a_failed_check(tmp_path):
    """Bench errors are named (file, import, name and syntax errors, by class); every other
    failure is a failed check: an assertion, a protocol checker's, a simulation timeout, a
    simulation an HDL assertion ended (cocotb's SimFailure), the package's own
    AssertionError subclasses (TimingViolation), a scoreboard's ValueError."""
    v = hw_sim.parse_results_xml(_xml(tmp_path, None, "AssertionError", "FileNotFoundError",
                                      "ProtocolError", "SimTimeoutError", "NameError"))
    assert (v["tests"], v["passed"], v["failed"], v["errored"]) == (6, 1, 5, 2)
    assert [f["kind"] for f in v["failures"]] == ["check", "error", "check", "check", "error"]
    checks = ("SimFailure", "TimingViolation", "ValueError", "ExceptionGroup", "KeyError",
              "AttributeError", "cocotb.result.SimFailure", "",
              "TimeoutError")  # a design that never answers (an OSError, but a hang)
    errors = ("OSError", "PermissionError", "IsADirectoryError", "ImportError",
              "ModuleNotFoundError", "SyntaxError", "IndentationError",
              "builtins.FileNotFoundError")
    v = hw_sim.parse_results_xml(_xml(tmp_path, *checks, *errors))
    assert [f["kind"] for f in v["failures"]] == ["check"] * len(checks) + ["error"] * len(errors)
    assert (v["failed"], v["errored"], v["passed"]) == (len(checks) + len(errors), len(errors), 0)
    # the junit <error> element is judged by its type too
    v = hw_sim.parse_results_xml(_xml(tmp_path, "AssertionError", "FileNotFoundError",
                                      tag="error"))
    assert [f["kind"] for f in v["failures"]] == ["check", "error"]


def _rec(metrics: dict) -> dict:
    return {"id": "x", "variant": "m", "ok": False, "ts": "t1", "link": "function",
            "tier": "sim_rtl", "unit": "u", "role": "candidate", "harness": "none",
            "params": {"N": 1},
            "metrics": {k: {"value": v, "unit": "bool" if isinstance(v, bool) else "count"}
                        for k, v in metrics.items()}}


def test_a_record_whose_failed_tests_were_all_bench_errors_catches_nothing():
    errored = _rec({"bit_exact": False, "tests": 1, "failed": 0, "tests_errored": 1})
    assert not controls.check_failure(errored)
    (v,) = controls.verdicts([errored], {"m": controls.Control("m", "w")})
    assert v.state == "NOT CAUGHT"
    both = _rec({"bit_exact": False, "tests": 2, "failed": 1, "tests_errored": 1})
    assert controls.check_failure(both)  # one test failed a check: caught


TB_ERROR = '''import cocotb


@cocotb.test()
async def reads_its_vectors(dut):
    with open("/nonexistent/vectors/cases.txt") as fh:  # the bench never gets to compare
        fh.read()
'''

TB_CHECK = '''import cocotb


@cocotb.test()
async def compares(dut):
    assert 1 + 1 == 3, "the output differs from the golden model"
'''


@needs_sim
@pytest.mark.parametrize("bench, caught", [(TB_ERROR, False), (TB_CHECK, True)],
                         ids=["bench_error", "failed_check"])
def test_an_rtl_bench_that_could_not_open_its_vectors_is_not_a_catch(tmp_path, bench, caught):
    """A control run whose bench raised before any comparison."""
    from agentsparse.flow import regress

    root = make_study(tmp_path, git=False)
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + '\n[[negative_control]]\nvariant = "m"\nwhy = "w"\n')
    (root / "tb" / "tiny_top").mkdir(parents=True)
    (root / "tb" / "tiny_top" / "test_tiny_top.py").write_text(bench)
    out = regress.Run(root, through="sim_rtl", only=["mirror", "sim_rtl"], variant="m",
                      echo=None).run()
    assert not out["ok"]
    [rec] = results.load(root)
    m = rec["metrics"]
    assert m["bit_exact"]["value"] is False and m["tests"]["value"] == 1
    assert controls.check_failure(rec) is caught
    (v,) = controls.verdicts([rec], controls.declared_quiet(
        {"negative_control": [{"variant": "m", "why": "w"}]}))
    assert v.state == ("caught" if caught else "NOT CAUGHT")
    if not caught:
        assert m["tests_errored"]["value"] == 1 and m["failed"]["value"] == 0


DUT = """module dut #(parameter int BAD = 0) (input logic clk, input logic rst_n,
                                          output logic [3:0] q);
  always_ff @(posedge clk) begin
    if (!rst_n) q <= '0; else q <= q + 4'd1;
  end
  always_ff @(posedge clk) begin
    if (rst_n) assert (BAD == 0 || q < 4'd3) else $error("q overflow");
  end
endmodule
"""
TB_DUT = """import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


@cocotb.test()
async def t(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(8):
        await RisingEdge(dut.clk)
"""


@needs_sim
def test_an_hdl_assertion_that_ends_the_simulation_is_a_failed_check(tmp_path):
    """An immediate assertion in the RTL fires and Verilator ends the
    simulation; cocotb records SimFailure. It was taken for a bench error."""
    from agentsparse.harness.lib import cocotb_run

    (tmp_path / "tb").mkdir()
    (tmp_path / "dut.sv").write_text(DUT)
    (tmp_path / "tb" / "test_dut.py").write_text(TB_DUT)
    r = cocotb_run.run(top="dut", sources=[str(tmp_path / "dut.sv")], test_module="test_dut",
                       test_dir=str(tmp_path / "tb"), build_dir=str(tmp_path / "build"),
                       parameters={"BAD": 1}, properties=False, timeout=300)
    assert not r["ok"] and r["failed"] == 1 and r["errored"] == 0, r.get("failures")
    assert r["failures"][0]["kind"] == "check"


def test_the_operator_unit_bench_record_splits_bench_errors_too(tmp_path):
    """The operator harness's unit-bench writer wrote bit_exact false with tests 1 for a
    bench that could not open its vectors, so a control read caught."""
    from agentsparse.harness.operator import cli as op_cli

    root = make_study(tmp_path, git=False)
    r = {"ok": False, "tests": 1, "passed": 0, "failed": 1, "errored": 1}
    lines = [{"memory": "hbm", "metrics": {"cycles": 10, "elems": 4}}]
    rec = op_cli._tb_record(root, "u", "candidate", None, r, lines, {"N": 4},
                            tmp_path / "build", ("candidate", "m"))
    m = rec["metrics"]
    assert m["tests_errored"]["value"] == 1 and m["failed"]["value"] == 0
    assert not controls.check_failure(rec)


def test_several_seeds_keep_a_failed_check_over_a_bench_error():
    """--seeds folded the first failing seed's counts: a bench error on seed 1 hid a failed
    check on seed 2."""
    from agentsparse.hwtools import sim_init

    runs = {1: {"ok": False, "tests": 1, "passed": 0, "failed": 1, "errored": 1,
                "failures": [{"test": "t", "message": "no file", "kind": "error"}]},
            2: {"ok": False, "tests": 1, "passed": 0, "failed": 1, "errored": 0,
                "failures": [{"test": "t", "message": "differs", "kind": "check"}]}}
    out = sim_init.run_seeds(lambda env: runs[int(env[sim_init.SEED_ENV])], [1, 2])
    assert (out["failed"], out["errored"]) == (1, 0) and "[ASP_SEED=2]" in \
        out["failures"][0]["test"]
    out = sim_init.run_seeds(lambda env: runs[1], [1, 3])  # only bench errors: kept
    assert (out["failed"], out["errored"]) == (1, 1)


def test_a_test_with_two_failure_elements_counts_once(tmp_path):
    """passed is the tests minus the failing tests, not minus the failure elements
    (each failing test once)."""
    p = tmp_path / "results.xml"
    p.write_text(XML.format(n=2, cases=(
        '<testcase classname="t" name="a"><failure message="x" type="AssertionError">t'
        '</failure><error message="y" type="FileNotFoundError">t</error></testcase>'
        '<testcase classname="t" name="b"></testcase>')))
    v = hw_sim.parse_results_xml(p)
    assert (v["tests"], v["passed"], v["failed"], v["errored"]) == (2, 1, 1, 0)
    assert len(v["failures"]) == 2
