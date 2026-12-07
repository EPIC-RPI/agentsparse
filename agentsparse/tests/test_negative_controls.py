"""Declared negative controls (results/controls.py): a variant that must fail.

2026-11-27 (found by a lane-group study): the study ran the harness on two planted
faults (``--variant mutant-acc42``, ``--variant mutant-swap``); their failing runs were
counted as failed runs, their passing ones asked for baselines, and only decisions.md said
these were expected. Declared in study.toml, a control's failing runs read "caught", no
record of it is a failed run or wants a baseline pair, and a control no point catches is a
PROBLEM."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_guide import SIM_OK, _git, make_study

from agentsparse import guide, results
from agentsparse.guide import advice
from agentsparse.results import controls

CONTROLS = ('\n[[negative_control]]\nvariant = "mutant-acc"\n'
            'why = "a narrowed accumulator: the bound rows overflow"\n'
            '\n[[negative_control]]\nvariant = "mutant-swap"\nwhy = "two lanes swapped"\n')


def test_the_declaration_reads_variants_and_refuses_an_entry_without_one():
    got = controls.declared({"negative_control": [{"variant": "a", "why": "w"},
                                                  {"variant": "b", "why": "v",
                                                   "params": {"ACC_W": 42}}]})
    assert got == {"a": controls.Control("a", "w"),
                   "b": controls.Control("b", "v", (("ACC_W", 42),))}
    assert controls.declared({}) == {}
    with pytest.raises(controls.ControlError, match="entry 2: needs variant"):
        controls.declared({"negative_control": [{"variant": "a", "why": "w"}, {"why": "x"}]})
    # a control names what it plants
    with pytest.raises(controls.ControlError, match=r"entry 1 \(a\): needs why"):
        controls.declared({"negative_control": [{"variant": "a"}]})
    assert controls.declared_quiet({"negative_control": 3}) == {}


def _rec(rid: str, variant: str, ok: bool, n: int, ts: str) -> dict:
    return {"id": rid, "variant": variant, "ok": ok, "ts": ts, "link": "behaviour",
            "tier": "sim_rtl", "unit": "u", "role": "candidate", "harness": "stream",
            "params": {"N": n}, "metrics": {"bit_exact": {"value": ok, "unit": "bool"}}}


def test_a_control_is_judged_on_the_latest_record_of_each_point():
    decl = {v: controls.Control(v, "w") for v in ("c", "d", "e")}
    rows = [_rec("1", "c", True, 1, "t1"), _rec("2", "c", False, 2, "t1"),  # caught at N=2
            _rec("3", "d", False, 1, "t1"), _rec("4", "d", True, 1, "t2"),  # fixed later
            _rec("5", None, False, 1, "t1")]
    got = {v.variant: v for v in controls.verdicts(rows, decl)}
    assert got["c"].state == "caught" and got["c"].caught == ["2"] and not got["c"].problem
    assert got["d"].state == "NOT CAUGHT" and got["d"].problem and got["d"].passed == ["4"]
    assert got["e"].state == "not run" and got["e"].runs == 0
    assert "caught at 1 of 2 point(s) (a check failed there" in got["c"].line()
    assert "NOT CAUGHT" in got["d"].line()


def _study(tmp_path: Path, declare: bool) -> Path:
    root = make_study(tmp_path)
    if declare:
        (root / "study.toml").write_text((root / "study.toml").read_text() + CONTROLS)
        _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "controls")
    for n, ok in ((1, True), (2, False)):
        for variant in ("mutant-acc", "mutant-swap"):
            results.append(root, results.record(
                root, link="behaviour", tier="sim_rtl", metrics={"bit_exact": (ok, "bool")},
                params={"W": 8, "N": n}, variant=variant, ok=ok, unit="tiny_top",
                tools={"t": "1"}))
    results.append(root, results.record(root, link="function", tier="sim_rtl",
                                        metrics=SIM_OK, params={"W": 8, "N": 4},
                                        unit="tiny_top", tools={"t": "1"}))
    return root


def test_asp_next_reads_caught_controls_not_failed_runs(tmp_path):
    before = guide.read(_study(tmp_path / "a", declare=False), lint=False)
    # undeclared, as in the study: two failed runs and two candidates wanting a baseline
    assert len(before.failed_runs) == 2 and len(before.unpaired) == 2
    state = guide.read(_study(tmp_path / "b", declare=True), lint=False)
    assert state.failed_runs == [] and state.failed == [] and state.unpaired == []
    assert [(v.variant, v.state) for v in state.controls] == \
        [("mutant-acc", "caught"), ("mutant-swap", "caught")]
    text = advice.render(state, guide.steps(state), limit=50)
    assert "negative control mutant-acc: caught at 1 of 2 point(s)" in text
    assert "0 failed run(s)" in text and "Pair" not in text
    assert state.to_dict()["evidence"]["negative_controls"][0]["state"] == "caught"


def test_a_control_no_point_catches_is_a_problem(tmp_path):
    root = make_study(tmp_path)
    (root / "study.toml").write_text((root / "study.toml").read_text() + CONTROLS)
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "controls")
    results.append(root, results.record(
        root, link="behaviour", tier="sim_rtl", metrics={"bit_exact": (True, "bool")},
        params={"W": 8, "N": 1}, variant="mutant-acc", unit="tiny_top", tools={"t": "1"}))
    state = guide.read(root, lint=False)
    found = guide.steps(state)
    titles = [s.title for s in found]
    assert "PROBLEM: negative control mutant-acc was not caught" in titles
    assert "Run the negative control mutant-swap" in titles
    problem = next(s for s in found if s.title.startswith("PROBLEM"))
    assert problem.blocking and "narrowed accumulator" in problem.why


def test_the_dossier_counts_controls_apart(tmp_path, monkeypatch):
    import agentsparse.dossier as dossier

    root = _study(tmp_path, declare=True)
    seen = {}

    class Spy(dossier.Builder):  # type: ignore[misc, valid-type]
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["b"] = self

    monkeypatch.setattr(dossier, "Builder", Spy)
    built = dossier.build(root, lint=False)
    b = seen["b"]
    assert b.failed_runs() == [] and len(b.control_rows) == 4
    assert all(r.get("variant") is None for r in b.rows)
    from agentsparse.dossier.doc import markdown

    page, audit = markdown(built.brief), markdown(built.audit)
    assert "negative control mutant-swap: caught" in page and "failed run(s)" not in page
    assert "Negative control mutant-acc: caught" in audit and "4 of declared negative" in audit


# ── only a check's failure catches; stale catches do not count ─────────


def _cost(rid: str, variant: str, wns: float, ts: str) -> dict:
    return {"id": rid, "variant": variant, "ok": True, "ts": ts, "link": "cost",
            "tier": "synth_fpga", "unit": "u", "role": "candidate", "harness": "stream",
            "params": {"N": 1, "clk_mhz": 300.0},
            "metrics": {"lut": {"value": 9, "unit": "count"},
                        "wns_ns": {"value": wns, "unit": "ns"}}}


def test_a_timing_miss_or_a_broken_run_catches_nothing_and_is_named():
    """3 passing behaviour records and a synthesis that missed timing read "caught" before
    (any failing record caught a control); a run that broke before a verdict did too."""
    decl = {"m": controls.Control("m", "a narrowed accumulator")}
    rows = [_rec(str(i), "m", True, i, "t1") for i in range(3)]
    rows += [_cost("c", "m", -0.2, "t1")]
    broken = _rec("b", "m", False, 9, "t1")
    broken["metrics"] = {}  # the run broke: no bit_exact, no tests
    (v,) = controls.verdicts(rows + [broken], decl)
    assert v.state == "NOT CAUGHT" and v.problem and v.caught == []
    assert {i for i, _ in v.other} == {"c", "b"}
    line = v.line()
    assert "NOT CAUGHT" in line and "2 other failure(s), which catch nothing" in line
    assert "cost at synth_fpga: wns_ns = -0.2" in line
    assert "no check verdict" in line
    # a failed test count is a check's failure too
    tests = _rec("t", "m", False, 7, "t1")
    tests["metrics"] = {"tests": {"value": 5, "unit": "count"},
                        "passed": {"value": 4, "unit": "count"}}
    (v,) = controls.verdicts(rows + [tests], decl)
    assert v.state == "caught" and v.caught == ["t"]


def test_a_control_caught_only_on_stale_records_asks_for_a_re_run():
    decl = {"m": controls.Control("m", "w")}
    rows = [_rec("1", "m", False, 1, "t1"), _rec("2", "m", True, 2, "t1")]
    (v,) = controls.verdicts(rows, decl, stale={"1", "2"})  # every point stale
    assert v.state == "stale" and not v.problem and v.caught_stale == ["1"]
    assert "re-run it" in v.line()


def test_fresh_passes_and_only_a_stale_catch_are_not_caught_now():
    """Review of 2026-11-27 (C1): the control ran on the design as it is and no check
    failed there; an older catch does not make that "stale: re-run it"."""
    decl = {"m": controls.Control("m", "w")}
    rows = [_rec("old", "m", False, 1, "t1"), _rec("a", "m", True, 2, "t2"),
            _rec("b", "m", True, 3, "t2")]
    (v,) = controls.verdicts(rows, decl, stale={"old"})
    assert v.state == "NOT CAUGHT" and v.problem
    assert v.line().startswith("negative control m: NOT CAUGHT (no check failed at any of "
                               "its 2 latest point(s)")
    assert "1 older point(s) stale (1 caught there)" in v.line()


def test_declared_params_keep_a_variant_at_other_values_an_ordinary_record(tmp_path):
    """A declared control names the values it plants; a record of the same variant at other
    values is a design record, in the failed-run count, not hidden as a control's."""
    root = make_study(tmp_path)
    (root / "study.toml").write_text(
        (root / "study.toml").read_text() + '\n[[negative_control]]\nvariant = "acc"\n'
        'why = "a 42-bit accumulator"\nparams = { N = 42 }\n')
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "controls")
    for n in (42, 8):
        results.append(root, results.record(
            root, link="behaviour", tier="sim_rtl", metrics={"bit_exact": (False, "bool")},
            params={"W": 8, "N": n}, variant="acc", ok=False, unit="tiny_top",
            tools={"t": "1"}))
    state = guide.read(root, lint=False)
    assert [r["params"]["N"] for r in state.failed_runs] == [8]
    assert [(v.variant, v.state, len(v.caught)) for v in state.controls] == [("acc", "caught", 1)]


def test_asp_next_asks_to_re_run_a_control_whose_catch_is_stale(tmp_path):
    from test_guide import SV

    root = _study(tmp_path, declare=True)
    (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV.replace("a + b", "a - b"))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "change")
    state = guide.read(root, lint=False)
    assert [(v.variant, v.state) for v in state.controls] == \
        [("mutant-acc", "stale"), ("mutant-swap", "stale")]
    titles = [s.title for s in guide.steps(state)]
    assert "Re-run the negative control mutant-acc" in titles


def test_a_record_where_no_test_ran_catches_nothing():
    """The operator's unit bench records bit_exact false with tests 0 for
    a build error, a missing results file or a timeout; that caught a control."""
    decl = {"m": controls.Control("m", "w")}
    built = _rec("b", "m", False, 1, "t1")
    built["metrics"] = {"bit_exact": {"value": False, "unit": "bool"},
                        "tests": {"value": 0, "unit": "count"}}
    (v,) = controls.verdicts([built], decl)
    assert v.state == "NOT CAUGHT" and v.other == [("b", "sim_rtl run with no check verdict "
                                                          "(it broke before one)")]
    built["metrics"]["tests"] = {"value": 3, "unit": "count"}  # tests ran: a check's verdict
    (v,) = controls.verdicts([built], decl)
    assert v.state == "caught"


# ── 2026-11-27, the lane-group study's first use ──────────────────────────────────────


def test_points_of_an_earlier_design_are_counted_apart():
    """A control re-run after a parameter change: the earlier points' records are stale.
    They counted in N with no mark ("caught at 2 of 20" for 10 points run now)."""
    decl = {"m": controls.Control("m", "w")}
    rows = [_rec("a", "m", False, 1, "t2"), _rec("b", "m", True, 2, "t2"),  # now
            _rec("c", "m", False, 3, "t1"), _rec("d", "m", True, 4, "t1")]  # earlier
    (v,) = controls.verdicts(rows, decl, stale={"c", "d"})
    assert v.state == "caught" and v.points == 2 and v.stale_points == 2
    assert v.line().startswith("negative control m: caught at 1 of 2 point(s)")
    assert "; 2 older point(s) stale (1 caught there)" in v.line()
    d = v.to_dict()  # asp next --json: its counts add up to the line's
    assert d["caught"] == ["a"] and d["passed"] == ["b"] and d["caught_stale"] == ["c"]
    assert d["passed_stale"] == ["d"] and d["points"] == 2 and d["stale_points"] == 2


def test_a_controls_failed_records_are_superseded_without_force(tmp_path):
    """asp results supersede refused a control's failed records as negative results of the
    design; they are evidence about the checks."""
    root = _study(tmp_path, declare=True)
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "--allow-empty",
         "-qm", "later")
    failed = [r for r in results.load(root) if r.get("variant") == "mutant-acc"
              and not r["ok"]]
    out = results.supersede(root, [failed[0]["id"]], "HEAD", "the design moved on")
    assert out[0]["status"] == "retracted"
    design = results.record(root, link="function", tier="sim_rtl",
                            metrics={"bit_exact": (False, "bool")}, params={"W": 8, "N": 9},
                            ok=False, unit="tiny_top", tools={"t": "1"})
    results.append(root, design)  # a failed design record stays a negative result
    with pytest.raises(results.RecordError, match="a negative result is not superseded"):
        results.supersede(root, [design["id"]], "HEAD", "x")


def test_a_control_run_says_its_failure_is_the_declared_catch(tmp_path, monkeypatch, capsys):
    """A run under a declared control's variant exits 1 (it did fail) and printed
    only that runs failed; a line now says the failure is the declared catch."""
    import argparse

    from agentsparse import cli

    root = make_study(tmp_path)
    (root / "study.toml").write_text((root / "study.toml").read_text() + CONTROLS)
    monkeypatch.chdir(root)

    def run(ok: bool):
        def func(args):
            results.append(root, results.record(
                root, link="behaviour", tier="sim_rtl", metrics={"bit_exact": (ok, "bool")},
                params={"W": 8, "N": 1}, variant="mutant-acc", ok=ok, unit="tiny_top",
                tools={"t": "1"}))
            return 0 if ok else 1
        return func

    for ok, code, said in ((False, 1, "is CAUGHT here"), (True, 0, "NOT CAUGHT by this run")):
        parser = argparse.ArgumentParser()
        parser.add_argument("-C", dest="chdir")
        parser.set_defaults(func=run(ok))
        monkeypatch.setattr(cli, "build_parser", lambda p=parser: p)
        monkeypatch.setenv("ASP_VARIANT", "mutant-acc")
        assert cli.main([]) == code
        out = capsys.readouterr().out
        assert "asp: declared negative control mutant-acc: " in out and said in out
    monkeypatch.setenv("ASP_VARIANT", "a-design-variant")  # not a control: no line
    assert cli.main([]) == 0 and "negative control" not in capsys.readouterr().out


def test_a_control_step_carries_its_command_or_says_why_not():
    """A stale or unrun control's step had no command, unlike every other step."""
    from types import SimpleNamespace

    st = SimpleNamespace(harness="stream")
    named = controls.Verdict("mutant-acc42", why="a 42-bit accumulator (asp harness sim "
                             "--points mutant_points.json --set ACC_W=42 --variant "
                             "mutant-acc42)", params=(("ACC_W", 42),))
    assert advice._control_command(st, named)[0] == [
        "asp harness sim --points mutant_points.json --set ACC_W=42 --variant mutant-acc42"]
    planted = controls.Verdict("m", why="narrow", params=(("ACC_W", 42),))
    assert advice._control_command(st, planted)[0] == [
        "asp harness sim --set ACC_W=42 --variant m"]
    st.harness = "none"
    assert advice._control_command(st, planted)[0] == [
        "asp regress --through sim_rtl --set ACC_W=42 --variant m"]
    cmds, why = advice._control_command(st, controls.Verdict("swap", why="two lanes"))
    assert cmds == [] and "No command is derived" in why and "--src" in why


def test_the_not_run_step_prints_the_command(tmp_path):
    root = make_study(tmp_path)
    (root / "study.toml").write_text(
        (root / "study.toml").read_text() + '\n[[negative_control]]\nvariant = "acc"\n'
        'why = "a narrow accumulator"\nparams = { N = 42 }\n')
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "controls")
    results.append(root, results.record(root, link="function", tier="sim_rtl",
                                        metrics=SIM_OK, params={"W": 8, "N": 4},
                                        unit="tiny_top", tools={"t": "1"}))
    step = next(s for s in guide.steps(guide.read(root, lint=False))
                if s.title == "Run the negative control acc")
    assert step.commands == ["asp regress --through sim_rtl --set N=42 --variant acc"]


def test_a_control_takes_only_its_own_command_and_quotes_its_values():
    """K1: `--variant mutant-acc42` matched a control named mutant-acc4 (a substring), and
    a value with a space was not quoted."""
    from types import SimpleNamespace

    st = SimpleNamespace(harness="none")
    other = controls.Verdict("mutant-acc4", why="see (asp harness sim --set ACC_W=42 "
                             "--variant mutant-acc42)", params=(("ACC_W", 4),))
    assert advice._control_command(st, other)[0] == [
        "asp regress --through sim_rtl --set ACC_W=4 --variant mutant-acc4"]
    spaced = controls.Verdict("m", why="w", params=(("MODE", "fast slow"),))
    assert advice._control_command(st, spaced)[0] == [
        "asp regress --through sim_rtl --set 'MODE=fast slow' --variant m"]


# ── a catch needs a comparison that happened, and every check's verdict is one ─────────


def _shaped(rid: str, link: str, tier: str, metrics: dict, ok: bool = False,
            harness: str = "none") -> dict:
    return {"id": rid, "variant": "m", "ok": ok, "ts": "t1", "link": link, "tier": tier,
            "unit": "u", "role": "candidate", "harness": harness, "params": {"N": 1},
            "metrics": {k: v if isinstance(v, dict) else {"value": v, "unit": "count"}
                        for k, v in metrics.items()}}


@pytest.mark.parametrize("shape", [
    # asp regress sim_c (g++ or Vitis csim): a bench that did not build, or could not open
    # its vectors, recorded bit_exact false with vectors 0 (a lane study: three such records
    # printed CAUGHT)
    ("function", "sim_c", {"bit_exact": {"value": False, "unit": "bool"}, "vectors": 0}),
    # asp xclbin record from a host log in which no pass or fail line matched
    ("function", "fpga", {"bit_exact": {"value": False, "unit": "bool"},
                          "outputs_checked": 0, "outputs_equal": 0}),
    # a system-check pair whose runs had no probe in common
    ("function", "sim_rtl", {"bit_exact": {"value": False, "unit": "bool"},
                             "judgments": 0, "probes_compared": 0}),
    # a system check that compared no block
    ("function", "sim_rtl", {"bit_exact": {"value": False, "unit": "bool"},
                             "blocks_checked": 0}),
])
def test_a_run_that_compared_nothing_catches_nothing(shape):
    link, tier, metrics = shape
    decl = {"m": controls.Control("m", "w")}
    rec = _shaped("x", link, tier, metrics)
    assert not controls.check_failure(rec)
    (v,) = controls.verdicts([rec], decl)
    assert v.state == "NOT CAUGHT" and v.other == [
        ("x", f"{tier} run with no check verdict (it broke before one)")]
    # the same shape with something compared is a check's failure
    counted = {k: (1 if not isinstance(val, dict) else val) for k, val in metrics.items()}
    assert controls.check_failure(_shaped("y", link, tier, counted))


def test_tests_that_ran_decide_whatever_the_other_counts_say():
    rec = _shaped("x", "function", "sim_rtl",
                  {"bit_exact": {"value": False, "unit": "bool"}, "tests": 3, "vectors": 0})
    assert controls.check_failure(rec)


def test_a_formal_counterexample_is_a_check_failure(tmp_path):
    """asp prove / asp equiv record a counterexample as link function, tier formal, with
    verdict counts and no bit_exact: it read "other failure, which catches nothing"."""
    from agentsparse.verify import prove

    root = make_study(tmp_path)
    written = []

    class Rec:
        def add(self, *, params_extra=None, **kw):
            r = results.record(root, variant="m", params=params_extra or {}, **kw)
            written.append(r)
            return r

    proofs = [prove.Proof("tiny_top", "default", "counterexample", detail="assert a_ok",
                          failed=["a_ok"], bmc_depth=20),
              prove.Proof("tiny_top", "W=4", "unknown", detail="timed out", bmc_depth=20,
                          params={"W": "4"})]
    prove.record_proofs(Rec(), proofs, {})
    cex, unknown = written
    assert controls.check_failure(cex)
    assert not controls.check_failure(unknown)  # no verdict: no catch
    decl = {"m": controls.Control("m", "w")}
    (v,) = controls.verdicts([cex, unknown], decl)
    assert v.state == "caught" and v.caught == [cex["id"]]
    assert [k for _, k in v.other] == ["function at formal: formal: no verdict (unknown)"]


@pytest.mark.parametrize("metrics", [
    {"deadlock_free": {"value": False, "unit": "bool"}, "runs": 2, "vectors": 1},
    # a stream mismatch: no hang, and the record carries no bit_exact (results.md)
    {"deadlock_free": {"value": True, "unit": "bool"}, "runs": 2, "vectors": 1},
])
def test_a_failed_stall_record_is_a_check_failure(metrics):
    """The stall step writes deadlock_free and no bit_exact; a deadlock or a mismatch read
    "run with no check verdict (it broke before one)"."""
    rec = _shaped("s", "function", "sim_rtl", metrics, harness="stall")
    assert controls.check_failure(rec)
    (v,) = controls.verdicts([rec], {"m": controls.Control("m", "w")})
    assert v.state == "caught"
    assert not controls.check_failure({**rec, "ok": True,
                                       "metrics": {**rec["metrics"], "deadlock_free":
                                                   {"value": True, "unit": "bool"}}})


TB_BENCH = """#include "hls_tb.h"
int main() { return hls_tb::run_all([](const std::string &dir) { return %s; }); }
"""


@pytest.mark.skipif(not __import__("shutil").which("g++"), reason="g++ not found")
@pytest.mark.parametrize("case", ["vectors_missing", "does_not_compile", "mismatch", "pass"])
def test_the_sim_c_record_says_bit_exact_only_when_the_bench_compared(tmp_path, monkeypatch,
                                                                     case):
    """asp regress sim_c through the portable g++ bench: a bench that did not build or could
    not open its vectors wrote bit_exact false (and so a CAUGHT control); now the record
    leaves bit_exact out, and a bench that compared and mismatched still writes false."""
    from agentsparse.flow import hls, regress

    root = tmp_path / "g"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "hls" / "gen").mkdir(parents=True)
    (root / "tb" / "hls").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "g"\nflavor = "hls"\ntop = "pt"\n'
                                     '[target]\nclk_mhz = 300\n'
                                     '\n[[negative_control]]\nvariant = "m"\nwhy = "w"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"G": 4}\n\n\ndef derive(p):\n    return {}\n')
    (root / "hw" / "hls" / "pt.cpp").write_text("void pt() {}\n")
    body = {"does_not_compile": "undeclared_name", "mismatch": "1"}.get(case, "0")
    (root / "tb" / "hls" / "tb_pt.cpp").write_text(TB_BENCH % body)

    def vectors(root_, values, out):
        if case != "vectors_missing":
            (out / "c1").mkdir(parents=True, exist_ok=True)
            (out / "cases.txt").write_text("c1\n")
        return {"ok": True, "cases": [{"name": "c1", "n": 4}], "dir": str(out)}

    monkeypatch.setattr(hls, "gen_vectors", vectors)
    monkeypatch.setattr(hls, "vitis", lambda *a, **k: {"ok": False, "skipped": True})
    out = regress.Run(root, through="sim_c", only=["sim_c"], variant="m", echo=None).run()
    [rec] = results.load(root)
    m = rec["metrics"]
    if case == "pass":
        assert out["steps"][-1]["status"] == "partial" and rec["ok"]
        assert m["bit_exact"]["value"] is True and m["vectors"]["value"] == 1
        return
    assert not rec["ok"] and out["steps"][-1]["status"] == "fail"
    caught = controls.check_failure(rec)
    if case == "mismatch":
        assert m["bit_exact"]["value"] is False and m["vectors"]["value"] == 1 and caught
    else:
        assert "bit_exact" not in m and m["vectors"]["value"] == 0 and not caught


# the Vitis csim half: real log text through hls.vitis (the vendor binary faked)
CSIM_LOGS = {
    "mismatch": ("INFO: [SIM 2] *************** CSIM start ***************\n"
                 "TB case=c1 mismatches=0\nTB case=c2 mismatches=3\n"
                 "TB 2 case(s), 1 failing\nTB FAIL\n"
                 "ERROR: [SIM 211-100] 'csim_design' failed: nonzero return value.\n", False),
    "pass": ("INFO: [SIM 2] *************** CSIM start ***************\n"
             "TB case=c1 mismatches=0\nTB case=c2 mismatches=0\n"
             "TB 2 case(s), 0 failing\nTB PASS\n"
             "INFO: [SIM 1] CSim done with 0 errors.\n", True),
    "does_not_compile": ("ERROR: [SIM 211-100] CSim file generation failed: compilation "
                         "error(s).\n", None),
    "vectors_missing": ("INFO: [SIM 2] *************** CSIM start ***************\n"
                        "cannot open /x/build/default/vectors/cases.txt\n"
                        "ERROR: [SIM 211-100] 'csim_design' failed: nonzero return value.\n",
                        None),
}


@pytest.mark.parametrize("case", sorted(CSIM_LOGS))
def test_the_vitis_csim_record_says_bit_exact_only_when_the_bench_compared(
        tmp_path, monkeypatch, case):
    """The csim record went through hls.vitis untested: put back the old metrics, or drop
    tb_verdict from its result, and a real mismatch lost its bit_exact (NOT CAUGHT)."""
    import contextlib
    from types import SimpleNamespace

    from agentsparse.flow import hls, regress

    log, want = CSIM_LOGS[case]
    root = tmp_path / "g"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "hls" / "gen").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "g"\nflavor = "hls"\ntop = "pt"\n'
                                     '[target]\nclk_mhz = 300\npart = "xcu280-fsvh2892-2L-e"\n'
                                     '\n[[negative_control]]\nvariant = "m"\nwhy = "w"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"G": 4}\n\n\ndef derive(p):\n    return {}\n')
    (root / "hw" / "hls" / "pt.cpp").write_text("void pt() {}\n")
    monkeypatch.setattr(hls, "gen_vectors", lambda r, v, out: {
        "ok": True, "cases": [{"name": "c1", "n": 4}], "dir": str(out)})
    monkeypatch.setattr(hls, "portable", lambda *a, **k: {"ok": False, "skipped": True})
    real = hls.tool_path
    monkeypatch.setattr(hls, "tool_path",
                        lambda name: "/opt/fake/vitis_hls" if name == "vitis_hls" else real(name))
    monkeypatch.setattr(hls, "vitis_version", lambda: "2023.2")
    monkeypatch.setattr(hls, "vendor_slot", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(hls.launch, "vitis_hls", lambda *a, **k: SimpleNamespace(
        timed_out=False, ran=True, output=log, returncode=0 if want else 1))
    out = regress.Run(root, through="sim_c", only=["sim_c"], variant="m", echo=None).run()
    [rec] = results.load(root)
    m = rec["metrics"]
    assert rec["note"] == "Vitis csim"
    if want is True:
        assert rec["ok"] and m["bit_exact"]["value"] is True and m["vectors"]["value"] == 2
        return
    assert not rec["ok"] and out["steps"][-1]["status"] == "fail"
    if want is False:
        assert m["bit_exact"]["value"] is False and m["vectors"]["value"] == 2
        assert controls.check_failure(rec)
    else:
        assert "bit_exact" not in m and m["vectors"]["value"] == 0
        assert not controls.check_failure(rec)


def test_a_scenario_control_is_caught_by_the_one_rule():
    """A scenario run under a control had its own rule: a run whose only call errored, with
    nothing judged, was ok and control_caught. It now asks
    controls.check_failure, as every other record kind does."""
    from agentsparse.bridge import scenario

    errored = {"backend": "fastsim", "mode": "host", "scenario_sha256": "ab",
               "calls": [{"unit": "u", "error": "the call did not run: build failed"}]}
    rec = scenario.build(None, errored, control="planted")
    m = {k: v["value"] for k, v in rec["metrics"].items()}
    assert m["judgments"] == 0 and m["control_caught"] is False and not rec["ok"]
    assert "NOT caught" in rec["note"]
    judged = {**errored, "calls": [{"unit": "u", "bit_exact": False},
                                   {"unit": "u", "bit_exact": True}]}
    rec = scenario.build(None, judged, control="planted")
    assert rec["ok"] and rec["metrics"]["control_caught"]["value"] is True
    assert scenario.build(None, {**errored, "calls": [{"unit": "u", "bit_exact": True}]},
                          control="planted")["metrics"]["control_caught"]["value"] is False


def _ref(rid, ts, ok, variant=None, commit="c1", dirty=False, params=None, workload="",
         tests=1, role="candidate", **kw):
    """A sim_rtl check record (bit_exact as its verdict), for the same-check rule."""
    r = {"id": rid, "ts": ts, "ok": ok, "link": "function", "tier": "sim_rtl", "unit": "u",
         "harness": "none", "role": role, "source": {"commit": commit, "dirty": dirty},
         "params": params or {}, "workload": workload,
         "metrics": {"tests": {"value": tests, "unit": "count"},
                     "bit_exact": {"value": ok, "unit": "bool"}}}
    if variant:
        r["variant"] = variant
    return {**r, **kw}


CTL = {"m": controls.Control("m", "planted", (("ACC_W", 42),))}
C = _ref("ctl", "t2", False, "m", params={"ACC_W": 42, "N": 64}, workload="A")


@pytest.mark.parametrize("name, design, state, unconfirmed", [
    # the same check at the same point and commit fails on the design too: shows nothing
    ("design fails at the point", [_ref("d", "t1", False, params={"ACC_W": 48, "N": 64},
                                        workload="A")], "design fails", []),
    ("design passes at the point", [_ref("d", "t1", True, params={"ACC_W": 48, "N": 64},
                                         workload="A")], "caught", []),
    ("no design record", [], "caught", ["ctl"]),
    ("another commit", [_ref("d", "t1", False, commit="c0", params={"ACC_W": 48, "N": 64},
                             workload="A")], "caught", ["ctl"]),
    # another workload or parameter is another point
    ("fails at another workload", [
        _ref("dA", "t1", True, params={"ACC_W": 48, "N": 64}, workload="A"),
        _ref("dB", "t1b", False, params={"ACC_W": 48, "N": 64}, workload="B")],
     "caught", []),
    ("passes at another workload", [
        _ref("dA", "t1", False, params={"ACC_W": 48, "N": 64}, workload="A"),
        _ref("dB", "t1b", True, params={"ACC_W": 48, "N": 64}, workload="B")],
     "design fails", []),
    ("fails at another parameter", [_ref("d", "t1", False, params={"ACC_W": 48, "N": 4096},
                                         workload="A")], "caught", ["ctl"]),
    ("a dirty design record", [_ref("d", "t1", False, dirty=True,
                                    params={"ACC_W": 48, "N": 64}, workload="A")],
     "caught", ["ctl"]),
    ("a design run that compared nothing", [_ref("d", "t1", False, tests=0,
                                                 params={"ACC_W": 48, "N": 64}, workload="A")],
     "caught", ["ctl"]),
    ("an asp mutate record after the failing design", [
        _ref("d", "t1", False, params={"ACC_W": 48, "N": 64}, workload="A"),
        _ref("mut", "t1b", True, params={"ACC_W": 48, "N": 64}, workload="A",
             metrics={"mutants_total": {"value": 5, "unit": "count"},
                      "mutants_killed": {"value": 5, "unit": "count"}})],
     "design fails", []),
    ("a baseline that passes after the failing design", [
        _ref("d", "t1", False, params={"ACC_W": 48, "N": 64}, workload="A"),
        _ref("b", "t1b", True, role="baseline", params={"ACC_W": 48, "N": 64}, workload="A")],
     "design fails", []),
    # the reference failed in some other way (no check's failure: it compared nothing is
    # not usable; a cost-like failure with no check verdict): the catch counts, unconfirmed
    ("the design failed without a check verdict", [
        _ref("d", "t1", False, params={"ACC_W": 48, "N": 64}, workload="A",
             metrics={"vectors": {"value": 3, "unit": "count"}})],
     "caught", ["ctl"]),
    ("another harness or unit", [
        _ref("h", "t1", False, harness="stream", params={"ACC_W": 48, "N": 64}, workload="A"),
        _ref("w", "t1", False, unit="w", params={"ACC_W": 48, "N": 64}, workload="A")],
     "caught", ["ctl"]),
])
def test_the_same_check_on_the_unmodified_design(name, design, state, unconfirmed):
    """A control's check failure against the same check on the unmodified design at the
    same point (its point without the planted parameters) and commit, from a clean
    measurement that compared something: it fails too, and the control shows nothing; it
    passes, and the catch is confirmed; else the catch counts, unconfirmed."""
    (v,) = controls.verdicts([*design, C], CTL)
    assert (v.state, v.unconfirmed) == (state, unconfirmed), name
    if state == "design fails":
        assert v.problem and v.design_fails[0][0] == "ctl"
        line = v.line()
        assert "the unmodified design fails this check too at the same point" in line
        assert "the control shows nothing" in line and "did not see" not in line


def test_the_same_check_rule_reaches_asp_next_and_the_dossier(tmp_path, monkeypatch):
    """The rule lives only where asp next and the dossier call it: a control's failing
    record beside the design failing the same check at the same point."""
    from agentsparse import dossier

    root = make_study(tmp_path)
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + '\n[[negative_control]]\nvariant = "m"\nwhy = "w"\n'
                                     'params = { N = 9 }\n')
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "control")
    for variant, n in ((None, 4), ("m", 9)):
        results.append(root, results.record(
            root, link="function", tier="sim_rtl", metrics={"bit_exact": (False, "bool"),
                                                            "tests": (1, "count")},
            params={"W": 8, "N": n}, variant=variant, ok=False, unit="tiny_top",
            tools={"t": "1"}))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "records")
    state = guide.read(root, lint=False)
    assert [v.state for v in state.controls] == ["design fails"]
    step = next(s for s in guide.steps(state) if "negative control m" in s.title)
    assert step.blocking and "fails the same check" in step.title
    assert "went unseen" not in step.why
    d = dossier.build(root, lint=False)
    text = dossier.markdown(d.audit) + dossier.markdown(d.brief)
    assert "the unmodified design fails this check too at the same point" in text



def test_the_rules_edges_each_decide_on_their_own():
    """Each clause below decides on its own (each was once removable without a test failing)."""
    from agentsparse.flow import hls

    # deadlock_free false catches on any record that carries it (not only harness stall)
    rec = _shaped("d", "function", "sim_rtl",
                  {"deadlock_free": {"value": False, "unit": "bool"}, "runs": 2})
    assert controls.check_failure(rec)
    # one count above 0 says something was compared, even beside a 0
    rec = _shaped("v", "function", "sim_rtl", {"bit_exact": {"value": False, "unit": "bool"},
                                               "vectors": 1, "judgments": 0})
    assert controls.compared(rec) is True and controls.check_failure(rec)
    # a bench that names its cases without counts and prints TB FAIL compared and failed
    m = hls.tb_metrics({"ok": False, **hls.tb_verdict("TB case=a\nTB case=b\nTB FAIL\n")})
    assert m == {"vectors": 2, "bit_exact": False}
    # a bench that mismatched, then crashed before its verdict line, still failed a check
    m = hls.tb_metrics({"ok": False, **hls.tb_verdict(
        "TB case=a mismatches=0\nTB case=b mismatches=2\ncannot read b/x.bin\n")})
    assert m == {"vectors": 2, "bit_exact": False}
    # a pass that compared no case is no bit-exact claim
    assert hls.tb_metrics({"ok": True, **hls.tb_verdict("TB PASS\n")}) == {"vectors": 0}


def _design_fails_records(root, git_dir) -> None:
    def git(*a):
        _git(git_dir, "-c", "user.name=t", "-c", "user.email=t@t", *a)

    for variant, n in ((None, 4), ("m", 9)):
        results.append(root, results.record(
            root, link="function", tier="sim_rtl", metrics={"bit_exact": (False, "bool"),
                                                            "tests": (1, "count")},
            params={"W": 8, "N": n}, variant=variant, ok=False, unit="tiny_top",
            tools={"t": "1"}))
    git("add", "-A")
    git("commit", "-qm", "records")


DECL_N9 = '\n[[negative_control]]\nvariant = "m"\nwhy = "w"\nparams = { N = 9 }\n'


def test_the_same_check_rule_reaches_asp_next_after_a_stale_control_point(tmp_path):
    """asp next judges controls twice, the second time with the stale ids: both calls see
    the design's records (a mutation of the second call survived)."""
    from test_guide import SV

    root = make_study(tmp_path)
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + DECL_N9)
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "control")
    results.append(root, results.record(  # an older point of the control, made stale below
        root, link="function", tier="sim_rtl", metrics={"bit_exact": (False, "bool"),
                                                        "tests": (1, "count")},
        params={"W": 16, "N": 9}, variant="m", ok=False, unit="tiny_top", tools={"t": "1"}))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "old point")
    (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV.replace("a + b", "a - b"))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "design change")
    _design_fails_records(root, root)
    state = guide.read(root, lint=False)
    (v,) = state.controls
    assert v.stale_points == 1 and v.state == "design fails", v.line()


def test_the_same_check_rule_reaches_the_dossier_of_a_study_inside_a_repository(tmp_path):
    """A study that is a directory of a larger repository: the dossier keeps its first
    judgement (no staleness pass), which must see the design's records too."""
    from agentsparse import dossier

    outer = tmp_path / "outer"
    root = make_study(outer, git=False)
    (root / "study.toml").write_text((root / "study.toml").read_text() + DECL_N9)
    _git(outer, "init", "-q", "-b", "main")
    _git(outer, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(outer, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "start")
    _design_fails_records(root, outer)
    d = dossier.build(root, lint=False)
    text = dossier.markdown(d.audit) + dossier.markdown(d.brief)
    assert "the unmodified design fails this check too at the same point" in text


def test_a_control_run_says_what_asp_next_says_when_the_design_fails_too(tmp_path, monkeypatch,
                                                                         capsys):
    """The note after a control run judged each record alone: "CAUGHT here", then asp next
    said the design fails the same check too."""
    import argparse

    from agentsparse import cli

    root = make_study(tmp_path)
    (root / "study.toml").write_text((root / "study.toml").read_text() + DECL_N9)
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "control")
    results.append(root, results.record(
        root, link="function", tier="sim_rtl", metrics={"bit_exact": (False, "bool"),
                                                        "tests": (1, "count")},
        params={"W": 8, "N": 4}, ok=False, unit="tiny_top", tools={"t": "1"}))
    monkeypatch.chdir(root)

    def func(args):
        results.append(root, results.record(
            root, link="function", tier="sim_rtl", metrics={"bit_exact": (False, "bool"),
                                                            "tests": (1, "count")},
            params={"W": 8, "N": 9}, variant="m", ok=False, unit="tiny_top",
            tools={"t": "1"}))
        return 1

    parser = argparse.ArgumentParser()
    parser.add_argument("-C", dest="chdir")
    parser.set_defaults(func=func)
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    monkeypatch.setenv("ASP_VARIANT", "m")
    assert cli.main([]) == 1
    out = capsys.readouterr().out
    assert "the unmodified design fails the same check too" in out and "CAUGHT here" not in out


def test_a_scenario_control_with_equal_judgments_and_an_errored_call_is_not_caught():
    """One call equal, one that only errored: bit_exact mixed the error in, and the control
    read caught. Errors are counted apart from the judgments."""
    from agentsparse.bridge import scenario

    doc = {"backend": "fastsim", "mode": "host", "scenario_sha256": "ab",
           "calls": [{"unit": "u", "bit_exact": True},
                     {"unit": "u", "error": "the call did not run"}]}
    rec = scenario.build(None, doc, control="m")
    m = {k: v["value"] for k, v in rec["metrics"].items()}
    assert m["judgments"] == 1 and m["bit_exact"] is True
    assert m["control_caught"] is False and not rec["ok"] and "NOT caught" in rec["note"]
    assert not scenario.build(None, doc)["ok"]  # as a run of the design: still failed
