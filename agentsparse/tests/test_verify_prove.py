"""``asp prove`` (SymbiYosys) and the same property files as live assertions in Verilator.

Escapes from a lint audit: E3 (a counter narrowed to half its width; benches, gls and mutation
testing all pass it) and a FIFO that accepts a push when full. Both are caught here, the
library modules are proven, and a proof under assumptions that rule out every transfer is
reported as possibly vacuous, not as proven."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.verify import prove

FIX = Path(__file__).parent / "fixtures" / "prove"
TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")
SIM_OK, SIM_WHY = cocotb_run.available()


def _fifo_props() -> prove.PropFile:
    return next(p for p in prove.library_props() if p.module == "asp_fifo")


def _bug(tmp_path: Path, name: str, old: str, new: str) -> Path:
    text = lib.SOURCES["asp_fifo"].read_text()
    assert old in text
    out = tmp_path / name / "asp_fifo.sv"
    out.parent.mkdir(parents=True)
    out.write_text(text.replace(old, new))
    return out


OVERFLOW = ("assign push_ready = (count_q != CNT_W'(DEPTH));",
            "assign push_ready = (count_q <= CNT_W'(DEPTH));")  # snippet 19's bug


def test_property_files_parse():
    pf = _fifo_props()
    assert pf.points == [{"WIDTH": "8", "DEPTH": "4"}, {"WIDTH": "3", "DEPTH": "2"}]
    kc = prove.parse(FIX / "kept_counter_props.sv")
    assert kc.module == "kept_counter" and kc.points == [{}, {"COUNT_W": "8"}]
    with pytest.raises(ValueError):
        prove.parse(FIX / "params.svh")


def test_sim_sources_follow_the_modules_a_design_defines():
    assert prove.sim_sources([FIX / "ok" / "kept_counter.sv"]) == []  # no props for it here
    got = prove.sim_sources([lib.SOURCES["asp_fifo"]])
    assert got[-1].name == "asp_fifo_props.sv"
    assert {p.name for p in got} >= {"asp_stream_in_chk.sv", "asp_stream_out_chk.sv",
                                     "asp_stream_order_chk.sv"}


# fx_silu_props.edges_q counts clock edges since power-up and saturates: the vendored
# fx_silu's valid pipeline has no reset, so its checker must not restart on one (a reset
# that cleared the count would only skip eight cycles of checking after it)
KEPT_UNRESET = {"fx_silu": {"u_props.edges_q"}}


@needs_sby
@pytest.mark.parametrize("module", sorted(p.module for p in prove.library_props()))
def test_library_modules_are_proven(module, tmp_path):
    """Proven at every point, every cover reached, and (since 2026-11-24) no checker
    register a reset leaves holding an old value."""
    out = prove.run(library=True, module=module, echo=None, workdir=tmp_path, timeout=120)
    assert out["ok"] and not out["unknown"], out
    assert {p["status"] for p in out["proofs"]} == {"proven"}
    assert all("cover statement(s) reached" in p["detail"] for p in out["proofs"])
    for p in out["proofs"]:
        regs = {u.split(" ")[0] for u in p["unreset"]}
        assert regs == KEPT_UNRESET.get(module, set()), (p["point"], p["unreset"])


@needs_sby
@pytest.mark.parametrize("bug,old,new,fails", [
    ("overflow", *OVERFLOW, "u_order_chk.a_capacity"),
    ("newest_first", "assign pop_data   = mem_q[rd_ptr_q];",
     "assign pop_data   = mem_q[wr_ptr_q - PTR_W'(1)];", "u_order_chk.a_in_order"),
])
def test_fifo_bugs_give_a_counterexample(bug, old, new, fails, tmp_path):
    src = _bug(tmp_path, bug, old, new)
    pr = prove.prove_one("asp_fifo", _fifo_props(), [src], [], {"WIDTH": "8", "DEPTH": "4"},
                         tmp_path / "proof", timeout=120)
    assert pr.status == "counterexample", pr
    assert any(f.endswith(fails) for f in pr.failed), pr.failed
    assert pr.trace and Path(pr.trace).is_file() and Path(pr.trace).suffix == ".vcd"
    assert "$var" in Path(pr.trace).read_text()  # a VCD a viewer opens


@needs_sby
def test_escape_e3_half_width_counter(tmp_path):
    """The correct counter is proven at 8 bits; the half-width one has a counterexample
    there (at 32 bits no proof or counterexample is reachable in seconds: the bug needs
    2^16 kept elements, which is why the property file declares the narrow point)."""
    props = prove.parse(FIX / "kept_counter_props.sv")
    good = prove.prove_one("kept_counter", props, [FIX / "ok" / "kept_counter.sv"], [FIX],
                           {}, tmp_path / "ok", timeout=60)
    bad = prove.prove_one("kept_counter", props, [FIX / "e3" / "kept_counter.sv"], [FIX],
                          {}, tmp_path / "e3", timeout=60)
    assert good.status == "proven", good
    assert bad.status == "counterexample" and bad.failed[0].endswith("u_props.a_count"), bad


@needs_sby
def test_assumptions_that_rule_out_every_transfer_are_not_a_proof(tmp_path):
    over = tmp_path / "asp_fifo_props.sv"
    over.write_text(_fifo_props().path.read_text() + (
        "module never_push (input logic push_valid);\n"
        "  always_comb m_never : assume (!push_valid);\nendmodule\n"
        "bind asp_fifo never_push u_never (.push_valid);\n"))
    pr = prove.prove_one("asp_fifo", prove.parse(over), [lib.SOURCES["asp_fifo"]], [],
                         {"WIDTH": "8", "DEPTH": "4"}, tmp_path / "proof", timeout=60)
    assert pr.status == "unknown" and "vacuous" in pr.detail, pr
    assert "c_transfer" in pr.detail


@pytest.mark.skipif(not SIM_OK, reason=f"simulator absent: {SIM_WHY}")
@pytest.mark.parametrize("bug", [False, True], ids=["correct", "overflow"])
def test_properties_are_live_assertions_in_simulation(bug, tmp_path):
    """The same property file, bound in the Verilator build: the bench checks nothing, and
    the overflowing FIFO fails at the cycle it accepts a fifth word."""
    src = _bug(tmp_path, "rtl", *OVERFLOW) if bug else lib.SOURCES["asp_fifo"]
    srcs = [src, *prove.sim_sources([src])]
    out = cocotb_run.run(top="asp_fifo", sources=srcs, test_module="test_fifo_fill",
                         test_dir=FIX, build_dir=tmp_path / "sim",
                         parameters={"WIDTH": 8, "DEPTH": 4}, timeout=300)
    if not bug:
        assert out["ok"], out.get("log_tail") or out.get("error")
        return
    assert out["ok"] is False
    log = (Path(out["build_dir"]) / "run.log").read_text()
    # the overwritten head word changes pop_data while the pop side is stalled
    m = re.search(r"\[(\d+)\] %Error: asp_stream_\w+\.sv:\d+: Assertion failed in "
                  r"asp_fifo\.u_(pop|order)_chk\.a_\w+", log)
    assert m, log[-3000:]


@pytest.mark.parametrize("result,status", [
    ({"ok": True, "skipped": True, "error": "no property files (hw/fv/<module>_props.sv)"},
     "skip"),
    ({"ok": True, "unknown": ["kept_counter [default]"], "summary": "s.json",
      "counts": {"proven": 1, "counterexample": 0, "unknown": 1, "error": 0},
      "proofs": []}, "partial"),
    ({"ok": False, "unknown": [], "summary": "s.json",
      "counts": {"proven": 0, "counterexample": 1, "unknown": 0, "error": 0},
      "proofs": [{"module": "kept_counter", "point": "COUNT_W=8", "status": "counterexample",
                  "detail": "fails u_props.a_count"}]}, "fail"),
])
def test_regress_prove_step(result, status, monkeypatch):
    """No property file or an unknown verdict is a gap (exit 3 on the verdict line), a
    counterexample fails the regression."""
    from types import SimpleNamespace

    from agentsparse.flow import regress

    monkeypatch.setattr(prove, "run", lambda *a, **k: result)
    step = regress.Step("prove")
    run = SimpleNamespace(root=FIX, overrides={}, unit=None, incdirs=[FIX])
    regress.Run.step_prove(run, step)
    assert step.status == status
    assert "prove" in regress.ORDER["rtl"] and regress.through_step("rtl", "prove") == "prove"
