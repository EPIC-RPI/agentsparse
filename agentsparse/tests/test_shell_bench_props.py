"""The operator shell's and the read adapter's property files in their own unit benches,
and the bench defects they exposed (2026-11-24, with the repairs of its design review).

- A module bench of a shell module binds the module's property file
  (``harness/operator/fv``) as live assertions, as a study's module bench binds the
  study's: until 2026-11-24 only whole-kernel simulations did, so a deliberately failing
  assertion in ``op_rd_probe_props.sv`` passed the unit bench. The canary tests plant one
  in a copy of the property directory and see each runner's bench fail on it.
- ``mp_rd_adapter_props.sv``: the read adapter's AXI master and accounting half, proven by
  ``asp prove --harness operator mp_rd_adapter`` at the shipped header; its response-side
  half, proven only at a narrow header point the file names (a harness proof at a named,
  smaller point, the point in the proof's name); both
  bound in the adapter's bench.
- ``mp_drain``'s bench withdrew a refused input word (its 512-bit point failed the live
  stream checker of the buffer): it now holds it, and reaches back-pressure.
- ``op_control``'s bench took its expected counters from the module's own start/run and
  never compared the golden busy trace: it now takes every expectation from the stimulus
  and the golden models.

The mutations these benches and proofs must catch (adapter, op_control) are in
``scripts/mutants.py`` (ids F-RA-*, F-OC-*), run by ``scripts/mutation_check.py``."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.memory_path import tb as mp_tb
from agentsparse.harness.operator import kernel
from agentsparse.harness.operator import tb as op_tb
from agentsparse.verify import prove

COCOTB, WHY_C = cocotb_run.available()
TOOLS = prove.tools()
needs_cocotb = pytest.mark.skipif(not COCOTB, reason=f"simulator absent: {WHY_C}")
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")
FV = kernel.FV_DIR
WIDE = {"BEAT_W": 512, "MAX_BURST": 64}  # the nightly wide point (test_harness_sim.py)


def _bound(r: dict) -> list[str]:
    """The property files the bench compiled (its Makefile's source list)."""
    text = (Path(r["build_dir"]) / "Makefile").read_text()
    line = next(ln for ln in text.splitlines() if ln.startswith("VERILOG_SOURCES"))
    return sorted(Path(s).name for s in line.split()[2:] if s.endswith(prove.SUFFIX))


# ── which property files a unit bench binds ─────────────────────────────────────────────

def test_each_shell_module_with_a_property_file_binds_it_in_its_bench():
    """Every module bench of the operator and memory-path harnesses binds exactly the
    harness property files of the modules it compiles; the sequencer's (formal only,
    frozen) are left out by name, nothing else is."""
    have = {p.name[:-len(prove.SUFFIX)] for p in FV.glob(f"*{prove.SUFFIX}")}
    seen = set()
    for mods, source, deps in ((op_tb.MODULES, op_tb._source, op_tb.DEPS),
                               (mp_tb.MODULES, mp_tb._source, mp_tb.DEPS)):
        for m in mods:
            srcs = [source(d) for d in deps.get(m, [])] + [source(m)]
            got = {p.name[:-len(prove.SUFFIX)] for p in op_tb.harness_props(srcs)
                   if p.name.endswith(prove.SUFFIX)}
            assert got == ({m} & have), (m, got)
            seen |= got
    assert seen == {"op_eng_sr_gate", "op_rd_probe", "op_wr_sr_gate", "mp_rd_adapter"}
    # op_wr_adapter has no unit bench (its proof and the kernel simulations check it); the
    # rest of the directory is the sequencer's
    left = have - seen - {"op_wr_adapter"}
    assert left and all(m.startswith(op_tb.FORMAL_ONLY) for m in left), left


def _canary(tmp_path: Path, monkeypatch, module: str, label_line: str) -> Path:
    """A copy of the harness property directory in which ``module``'s file asserts that
    no request is ever taken (a property every bench breaks at its first request)."""
    fv = tmp_path / "fv"
    shutil.copytree(FV, fv)
    path = fv / f"{module}_props.sv"
    text = path.read_text()
    assert label_line in text, label_line
    path.write_text(text.replace(label_line, label_line
                                 + "\n      a_canary : assert (!(req_valid && req_ready));", 1))
    monkeypatch.setattr(op_tb, "HARNESS_FV", fv)
    return path


@needs_cocotb
def test_a_failing_shell_property_fails_the_unit_bench(tmp_path, monkeypatch):
    """The canary of the review (op_rd_probe): before 2026-11-24 this bench passed. (The
    bench with the real file passes: tests/test_operator_sim.py, nightly.)"""
    _canary(tmp_path, monkeypatch, "op_rd_probe",
            "      a_owed_order : assert (issue_q <= back_q);")
    r = op_tb.run_module_tb("op_rd_probe", tmp_path / "canary")
    assert r["ok"] is False, r
    assert _bound(r) == ["op_rd_probe_props.sv"]
    assert "a_canary" in (Path(r["build_dir"]) / "run.log").read_text()


@needs_cocotb
def test_a_failing_adapter_property_fails_the_memory_path_bench(tmp_path, monkeypatch):
    _canary(tmp_path, monkeypatch, "mp_rd_adapter",
            "      a_ar_one_per_request : assert (m_arvalid == held_q);")
    r = mp_tb.run_module_tb("mp_rd_adapter", tmp_path / "canary")
    assert r["ok"] is False, r
    assert "a_canary" in (Path(r["build_dir"]) / "run.log").read_text()


# ── the read adapter's property file ────────────────────────────────────────────────────

@needs_cocotb
@pytest.mark.parametrize("seed", ["1", "6"])
def test_read_adapter_bench_with_its_properties(tmp_path, seed, monkeypatch):
    """Seed 6: a random initial state where the checkers' "a reset has passed" flags
    sample the first reset write on either side of the clock edge at time 0; the proof's
    lemma that they agree (a_seen_same) fired there before it was made formal only."""
    monkeypatch.setenv("ASP_SEED", seed)
    r = mp_tb.run_module_tb("mp_rd_adapter", tmp_path)
    assert r["ok"], r.get("log_tail") or r
    assert _bound(r) == ["asp_fifo_props.sv", "mp_rd_adapter_props.sv"]


# The adapter's file names two points: the shipped header (half 1, the AXI master and
# accounting) and a narrow one, one tag bit, four outstanding, a four-deep FIFO, at which
# asp prove renders the harness headers and half 2 (toward
# the unit) is compiled in too. A proof at the narrow point carries it in its name.
NARROW = {"TAG_W": 1, "MAX_OUTSTANDING": 4, "RSP_FIFO_DEPTH": 4}
NARROW_NAME = "TAG_W=1,MAX_OUTSTANDING=4,RSP_FIFO_DEPTH=4"
MASTER_ASSUMES = ["m_req_shape", "m_r_open", "u_req_chk.m_valid_held",
                  "u_req_chk.m_data_stable", "u_r_chk.m_valid_held", "u_r_chk.m_data_stable"]


def _names(p) -> list[str]:
    return sorted(a["name"].split(".", 1)[-1] for a in p["assumptions"])


def test_a_harness_point_renders_its_header_and_names_the_proof(tmp_path, monkeypatch):
    """Decision H, the mechanism alone (no solver): asp prove --harness gives each point of
    the file its own include path (the narrow one first: the harness headers rendered at
    that point, the names taken out of the module parameters), names each proof by its
    point, and writes the point into the run's record (summary.json)."""
    seen = []

    def fake(module, props, design, incdirs, point, workdir, *, module_params=None, **kw):
        seen.append((point, list(incdirs), module_params))
        return prove.Proof(module, prove.point_name(point), "proven", "fake",
                           params=dict(point))

    monkeypatch.setattr(prove, "prove_one", fake)
    monkeypatch.setattr(prove, "tools", lambda: {"ok": True})
    lines: list[str] = []
    out = prove.run(harness="operator", module="mp_rd_adapter", echo=lines.append,
                    workdir=tmp_path)
    (d_point, d_inc, d_g), (n_point, n_inc, n_g) = seen
    _, _, inc = prove.harness_props("operator")
    assert d_point == {} and d_inc == inc and d_g == {}
    assert n_point == {k: str(v) for k, v in NARROW.items()} and n_g == {}
    assert n_inc[1:] == inc and n_inc[0] != inc[0]
    header = (n_inc[0] / "mp_params.svh").read_text()
    for k, v in NARROW.items():
        assert re.search(rf"`define MP_{k} {v}\b", header), (k, header)
    assert [p["point"] for p in out["proofs"]] == ["default", NARROW_NAME]
    assert any(f"mp_rd_adapter [{NARROW_NAME}]" in ln for ln in lines), lines
    record = json.loads(Path(out["summary"]).read_text())
    assert [(p["point"], p["params"]) for p in record["proofs"]] == \
        [("default", {}), (NARROW_NAME, {k: str(v) for k, v in NARROW.items()})]


def _il(*checks: tuple[str, str, str]) -> str:
    """A design's formal cells as yosys RTLIL writes them: (flavor, cell name, src file)."""
    return "".join(f'  attribute \\src "{f}:3.1-3.20"\n  cell $check \\{n}\n'
                   f'    parameter \\FLAVOR "{fl}"\n  end\n' for fl, n, f in checks)


def test_a_verdict_names_the_part_of_the_file_it_compiled(tmp_path, monkeypatch):
    """A point at which a generate branch (or an ifdef) leaves assertions of the property
    file out: the verdict's printed name and its summary.json entry say how many of the
    file's assertions were compiled and which were not; the one that compiled them all
    says nothing more. Derived from the proof's design, for any file (no solver)."""
    props = tmp_path / "m_props.sv"
    props.write_text("module m_props;\n  a_one : assert (1);\n  if (W) begin : g\n"
                     "    a_two : assert (1);  // b_no : assert (0) in a comment\n"
                     "  end\n  m_env : assume (1);\n  c_seen : cover (1);\nendmodule\n")
    half = _il(("assert", "u_props.a_one", "m_props.sv"), ("assume", "u_props.m_env",
               "m_props.sv"), ("assert", "u_props.u_chk.a_held", "asp_stream_out_chk.sv"))
    full = half + _il(("assert", "u_props.g.a_two", "m_props.sv"))
    assert prove.compiled_part(props, half, tmp_path) == (
        ["a_two"], "1 of 2 assertions of m_props.sv compiled")
    assert prove.compiled_part(props, full, tmp_path) == ([], "")

    def fake(module, props, design, incdirs, point, workdir, **kw):
        missing, part = ((["a_rsp_owed"], "20 of 21 assertions of x_props.sv compiled")
                         if not point else ([], ""))
        return prove.Proof(module, prove.point_name(point), "proven", "fake",
                           params=dict(point), not_compiled=missing, part=part)

    monkeypatch.setattr(prove, "prove_one", fake)
    monkeypatch.setattr(prove, "tools", lambda: {"ok": True})
    lines: list[str] = []
    out = prove.run(harness="operator", module="mp_rd_adapter", echo=lines.append,
                    workdir=tmp_path / "w")
    verdicts = [ln for ln in lines if ln.lstrip().startswith("PROVEN")]
    shipped = next(ln for ln in verdicts if "[default" in ln)
    assert "[default: 20 of 21 assertions of x_props.sv compiled]" in shipped, shipped
    assert "NOT compiled at this point: a_rsp_owed" in shipped, shipped
    narrow = next(ln for ln in verdicts if f"[{NARROW_NAME}]" in ln)
    assert "NOT compiled" not in narrow
    record = json.loads(Path(out["summary"]).read_text())
    assert [(p["point"], p["part"], p["not_compiled"]) for p in record["proofs"]] == [
        ("default", "20 of 21 assertions of x_props.sv compiled", ["a_rsp_owed"]),
        (NARROW_NAME, "", [])]


@needs_sby
def test_read_adapter_is_proven_at_both_points(tmp_path):
    """asp prove's own run of the file: half 1 at the shipped header, named "default";
    both halves at the narrow point, named by it. NOT a proof of half 2 at the shipped
    header (the file's header says so)."""
    out = prove.run(harness="operator", module="mp_rd_adapter", echo=None, workdir=tmp_path)
    assert out["ok"] and not out["unknown"], out["proofs"]
    shipped, narrow = out["proofs"]
    assert shipped["point"] == "default" and narrow["point"] == NARROW_NAME
    assert shipped["status"] == narrow["status"] == "proven", out["proofs"]
    assert shipped["covers_reached"] >= 10 and narrow["covers_reached"] >= 13
    assert shipped["unreset"] == narrow["unreset"] == []
    # the shipped point compiles half 1 only, and its verdict says so; the narrow one all
    assert shipped["part"].endswith("assertions of mp_rd_adapter_props.sv compiled"), shipped
    assert {"a_rsp_owed", "a_rsp_for_request", "a_followed_beats"} <= \
        set(shipped["not_compiled"]), shipped["not_compiled"]
    assert narrow["part"] == "" and narrow["not_compiled"] == []
    # what each rests on: the unit's contract and the AXI slave's rules, nothing else
    assert _names(shipped) == sorted(MASTER_ASSUMES), shipped["assumptions"]
    assert _names(narrow) == sorted([*MASTER_ASSUMES, "gen_rsp.m_r_followed"]), \
        narrow["assumptions"]


def test_rd_probe_names_the_assertion_its_assumption_stands_for():
    """op_rd_probe's proof assumes the adapter's guarantee; the comment on the
    assumption names the assertion that proves it (asp prove prints it, unchecked)."""
    text = (FV / "op_rd_probe_props.sv").read_text()
    line = next(ln for ln in text.splitlines() if "m_rsp_owed : assume" in ln)
    assert "mp_rd_adapter.a_rsp_for_request" in line
    index = prove.assertion_index([prove.parse(FV / "mp_rd_adapter_props.sv")])
    assert "a_rsp_for_request" in index["mp_rd_adapter"]


# ── bench defects ───────────────────────────────────────────────────────────────────────

@needs_cocotb
def test_drain_bench_holds_a_refused_word_and_reaches_back_pressure(tmp_path):
    """The wide point, where the buffer fills: with the old bench the live checker of the
    buffer's push side failed (u_buf.u_push_chk.m_valid_held)."""
    r = mp_tb.run_module_tb("mp_drain", tmp_path, WIDE)
    assert r["ok"], r.get("log_tail") or r
    log = (Path(r["build_dir"]) / "run.log").read_text()
    refused = [int(x) for x in re.findall(r"stimulus: n=\d+ refused=(\d+)", log)]
    assert len(refused) == 4 and sum(refused) >= 10, refused


@needs_cocotb
def test_wr_sr_gate_bench_runs_until_every_phase_is_seen(tmp_path, monkeypatch):
    """Seed 3: the rarest phase (an early beat with its request shown) does not occur in
    the first 60,000 cycles; the bench used to stop there and fail its own coverage."""
    monkeypatch.setenv("ASP_SEED", "3")
    r = op_tb.run_module_tb("op_wr_sr_gate", tmp_path)
    assert r["ok"], r.get("log_tail") or r


@needs_cocotb
def test_control_bench_against_the_golden(tmp_path):
    r = op_tb.run_module_tb("op_control", tmp_path)
    assert r["ok"], r.get("log_tail") or r
