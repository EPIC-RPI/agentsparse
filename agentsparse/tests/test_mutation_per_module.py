"""Mutation records per module (asp mutate --module M): each module's latest record is its
own row, and the study's line is over all of them.

Found 2026-11-27 (a lane-group study, fifteen modules mutated one by one): every record
named the study's top as its unit at the base point, so all were one point and the latest
(the top's own run, no survivor) stood for the study. The dossier's audit showed one row and
"every mutant killed or proved equivalent" while six other modules had survivors, and the
design browser's top page read "1 of 2 mutants killed" for a run with one kill, one proved
equivalent and eight invalid. The mutated module is now part of the record's point
(params.mutated; results.md, "Kinds and the clock")."""

from __future__ import annotations

from pathlib import Path

from test_guide import SIM_OK, _git, make_study

from agentsparse import results
from agentsparse.browser import evidence as bev
from agentsparse.dossier import evidence as dev

LEAF = """// Module:     tiny_leaf (y >= a)
// Function:   Passes a number (y >= a).
// Golden:     model/tiny.py::add (y >= a)
// Latency:    combinational
// Interfaces: a; y
// Parameters: W

`include "params.svh"

module tiny_leaf (
    input  logic [`W-1:0] a,
    output logic [`W-1:0] y
);
  assign y = a;
endmodule
"""


def _mut(root: Path, mutated: str | None, killed: int, survived: int, equivalent: int = 0,
         invalid: int = 0, note: str | None = None, seed: int = 1, of: int = 40,
         files: list[str] | None = None, tools: dict | None = None,
         artifacts: list[str] | None = None) -> dict:
    total = killed + survived + equivalent
    metrics = {"mutants_total": (total, "count"), "mutants_killed": (killed, "count"),
               "mutants_survived": (survived, "count"),
               "mutants_equivalent": (equivalent, "count"),
               "mutants_invalid": (invalid, "count")}
    if killed + survived:
        metrics["mutation_score"] = (round(killed / (killed + survived), 4), "ratio")
    params = {"W": 8, "N": 4, **({"mutated": mutated} if mutated else {})}
    if note is None:  # as asp mutate writes it
        mod = mutated if mutated not in (None, "all") else "tiny_top"
        per = "; ".join(f"hw/rtl/{f}.sv: {f}" for f in (files or [mod]))
        surv = " | ".join(f"hw/rtl/{mod}.sv:{i + 1} [rel] `>=` -> `>`"
                          for i in range(survived))
        note = (f"seed {seed}, {total + invalid} of {of} mutants sampled, operators rel; "
                f"testbenches x; benches per mutated file: {per}"
                + (f"; survived: {surv}" if surv else ""))
    rec = results.record(root, link="function", tier="sim_rtl", ok=True, unit="tiny_top",
                         metrics=metrics, params=params,
                         tools={"verilator": "5", **(tools or {})}, note=note,
                         artifacts=artifacts or [])
    results.append(root, rec)
    return rec


def test_the_mutated_module_of_new_and_older_records():
    assert dev.mutated_module({"params": {"mutated": "l4_acc"}}) == "l4_acc"
    assert dev.mutated_module({"params": {"mutated": "all"}}) == dev.ALL_MODULES
    one = {"params": {}, "note": "seed 1; benches per mutated file: hw/rtl/l4_acc.sv: "
                                 "l4_acc,l4_unit; survived: hw/rtl/l4_acc.sv:3 x"}
    assert dev.mutated_module(one) == "l4_acc"
    two = {"params": {}, "note": "benches per mutated file: hw/rtl/a.sv: a; hw/rtl/b.sv: b"}
    assert dev.mutated_module(two) == dev.ALL_MODULES
    assert dev.mutated_module({"params": {}, "note": "seed 1"}) == dev.UNKNOWN_MODULE


def _study(tmp_path: Path) -> Path:
    root = make_study(tmp_path)
    (root / "hw" / "rtl" / "tiny_leaf.sv").write_text(LEAF)
    (root / "hw" / "rtl" / "tiny_mid.sv").write_text(LEAF.replace("tiny_leaf", "tiny_mid"))
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "modules")
    results.append(root, results.record(root, link="function", tier="sim_rtl",
                                        metrics=SIM_OK, params={"W": 8, "N": 4},
                                        unit="tiny_top", tools={"t": "1"}))
    return root


def _audit(root: Path) -> str:
    import agentsparse.dossier as dossier
    from agentsparse.dossier.doc import markdown

    return markdown(dossier.build(root, lint=False).audit)


def _line(audit: str) -> str:
    return next(x for x in audit.splitlines() if x.startswith("*Over every fresh"))


def _row(audit: str, label: str) -> str:
    return next(x for x in audit.splitlines() if x.startswith(f"| {label} |"))


def test_each_module_is_a_row_and_the_study_line_counts_every_module(tmp_path):
    root = _study(tmp_path)
    leaf = _mut(root, "tiny_leaf", killed=8, survived=3)  # survivors here...
    _mut(root, "tiny_top", killed=1, survived=0, equivalent=1, invalid=8)  # ...not here
    audit = _audit(root)
    assert "· 2 module run(s)" in audit
    assert _row(audit, "tiny_leaf").startswith("| tiny_leaf | base | 1 | 11 of 40 | 8 | 3 |")
    assert _row(audit, "tiny_top").startswith("| tiny_top | base | 1 | 10 of 40 | 1 | 0 |")
    line = _line(audit)
    assert "3 survivor(s): tiny_leaf 3 (3 state not recorded)" in line
    assert "every mutant killed" not in line
    assert "No mutation record for 1 module(s): `tiny_mid`" in line
    assert leaf["params"]["mutated"] == "tiny_leaf"


def test_every_mutant_killed_is_said_only_when_every_module_is_clean(tmp_path):
    root = _study(tmp_path)
    for m in ("tiny_leaf", "tiny_mid", "tiny_top"):
        _mut(root, m, killed=4, survived=0)
    line = _line(_audit(root))
    assert "every mutant killed or proved equivalent" in line and "No mutation" not in line


def test_justified_is_read_only_from_a_survivor_line_never_from_prose(tmp_path):
    """Review of 2026-11-27 (M1): any citing entry matching "justif" marked every
    survivor justified, "not justified yet" included; a lane-group study's two open bench
    gaps read "(justified)"."""
    root = _study(tmp_path)
    leaf = _mut(root, "tiny_leaf", killed=8, survived=3)
    dec = root / "decisions.md"
    dec.write_text(f"# Decisions\n\n## 2026-11-27: mutation\n\n{leaf['id']}: the survivors "
                   "are not justified yet; Justified for the others.\n")
    audit = _audit(root)
    assert "justified" not in _row(audit, "tiny_leaf").replace("not justified", "")
    assert "3 state not recorded; discussed in decisions.md (2026-11-27: mutation)" in \
        _row(audit, "tiny_leaf")
    dec.write_text(dec.read_text() + "\n- survivor hw/rtl/tiny_leaf.sv:1: justified: a "
                   "reset value never read\n- survivor `hw/rtl/tiny_leaf.sv:2`: open: no bench "
                   "sends n = 0\n")
    audit = _audit(root)
    assert "3 survivor(s): 1 justified, 1 open, 1 state not recorded" in _row(audit,
                                                                            "tiny_leaf")
    assert "tiny_leaf 3 (1 justified, 1 open, 1 state not recorded)" in _line(audit)


def test_a_later_smaller_run_does_not_erase_an_earlier_runs_survivors(tmp_path):
    """M2: a later run of the same module with another seed and a smaller sample, no
    survivor, replaced the earlier one: its four survivors left the line."""
    root = _study(tmp_path)
    _mut(root, "tiny_leaf", killed=8, survived=4, of=21)
    _mut(root, "tiny_leaf", killed=2, survived=0, seed=7, of=21)
    audit = _audit(root)
    row = _row(audit, "tiny_leaf")
    assert row.startswith("| tiny_leaf | base | 2 | 2 of 21 | 2 | 0 | 0 | 0 | 1 | 4 | "
                          "4 survivor(s)")
    assert "every mutant killed" not in row and "tiny_leaf 4" in _line(audit)


def test_records_with_no_module_recorded_are_rows_of_their_own(tmp_path):
    """M3: every record from before the module was recorded shared one row, the latest
    shown, so a survivor of another one was hidden; the count of module runs took it as a
    module."""
    root = _study(tmp_path)
    _mut(root, None, killed=3, survived=1, note="seed 1, 4 of 9 mutants sampled; survived: "
         "hw/rtl/tiny_mid.sv:3 [rel] `>` -> `>=`")
    _mut(root, None, killed=8, survived=0, note="seed 1, 8 of 8 mutants sampled")
    _mut(root, "tiny_leaf", killed=4, survived=0)
    audit = _audit(root)
    assert "· 1 module run(s), 2 record(s) whose module was not recorded" in audit
    rows = [x for x in audit.splitlines() if x.startswith("| module not recorded |")]
    assert len(rows) == 2 and any("| 1 survivor(s)" in x for x in rows)
    line = _line(audit)
    assert "1 survivor(s): module not recorded (" in line and "every mutant" not in line


def test_a_run_over_every_module_covers_the_files_it_names_or_says_it_does_not(tmp_path):
    """N3: with a run over every module, no module was named as never mutated."""
    root = _study(tmp_path)
    _mut(root, "all", killed=4, survived=0, files=["tiny_top", "tiny_leaf"])
    line = _line(_audit(root))
    assert "No mutation record for 1 module(s): `tiny_mid`." in line
    root2 = _study(tmp_path / "b")
    _mut(root2, "all", killed=4, survived=0, note="seed 1, 4 of 9 mutants sampled")
    line = _line(_audit(root2))
    assert "a run over every module does not say which modules it sampled" in line


def test_the_browser_puts_a_module_run_on_its_module_and_counts_its_outcomes():
    rec = {"metrics": {"mutants_total": {"value": 2}, "mutants_killed": {"value": 1},
                       "mutants_survived": {"value": 0}, "mutants_equivalent": {"value": 1},
                       "mutants_invalid": {"value": 8}}}
    assert bev._function_text(rec) == ("mutation", "1 killed, 1 equivalent, 8 invalid")


def test_the_browser_module_page_shows_its_own_mutation_run(tmp_path):
    root = _study(tmp_path)
    _mut(root, "tiny_leaf", killed=8, survived=3)
    _mut(root, "tiny_top", killed=1, survived=0, equivalent=1, invalid=8)
    ev, _ = bev.collect(root, {"W": 8, "N": 4}, {"tiny_top", "tiny_leaf", "tiny_mid"},
                        check_stale=False)
    leaf = [i.text for i in ev["tiny_leaf"].function if i.tier == "mutation"]
    top = [i.text for i in ev["tiny_top"].function if i.tier == "mutation"]
    assert leaf == ["8 killed, 3 survived"] and top == ["1 killed, 1 equivalent, 8 invalid"]


def test_asp_mutate_flushes_each_progress_line(monkeypatch):
    """Found 2026-11-27: ``asp mutate > log`` held every line until the run ended (print to
    a file is block-buffered), so a script could not tell a hung run from a slow one."""
    import argparse
    import io
    import sys

    from agentsparse.verify import cli as vcli
    from agentsparse.verify import mutate

    class Out(io.StringIO):
        def __init__(self):
            super().__init__()
            self.seen: list[str] = []

        def flush(self):
            self.seen.append(self.getvalue())

    out = Out()

    def fake_run(**kw):
        kw["echo"]("[1/2] killed  hw/rtl/x.sv:4")
        assert "[1/2] killed" in "".join(out.seen)  # out before the next line is made
        kw["echo"]("[2/2] killed  hw/rtl/x.sv:5")
        return {"ok": True}

    monkeypatch.setattr(mutate, "run", fake_run)
    monkeypatch.setattr(sys, "stdout", out)
    args = argparse.Namespace(ops=None, list=False, set=None, max=2, seed=1, jobs=1,
                              module=None, no_record=True, json=False, timeout=None,
                              all_benches=False, role=None, variant=None)
    vcli.cmd_mutate(args)
    assert "[2/2] killed" in "".join(out.seen)


def test_the_browser_cost_line_says_how_the_ports_were_timed():
    """Review of 2026-11-27 (N1): the browser showed a timed run's WNS unlabelled."""
    timed = {"tier": "synth_fpga", "params": {"io_delay_ns": "1.5/2.2"},
             "metrics": {"lut": {"value": 4851, "unit": "count"},
                         "wns_ns": {"value": 0.463, "unit": "ns"}}}
    assert bev._cost_text(timed).endswith("(ports in 1.5 ns / out 2.2 ns)")
    assert bev._cost_text({**timed, "params": {}}).endswith("(ports untimed)")
    assert "ports" not in bev._cost_text({**timed, "tier": "est_fpga"})


def test_survivors_a_record_counts_but_does_not_name_are_kept(tmp_path):
    """A record whose note does not list its survivors still has them: never "every
    mutant killed" for it (found by the gate on the first version of the fresh-run union)."""
    root = _study(tmp_path)
    _mut(root, "tiny_leaf", killed=9, survived=3, note="seed 1, 12 of 40 mutants sampled")
    audit = _audit(root)
    assert "| 3 | 3 survivor(s): 3 state not recorded" in _row(audit, "tiny_leaf")
    assert "every mutant killed" not in _line(audit)


def _listing(root: Path, where: str, killed: list[tuple[str, int]]) -> tuple[str, str]:
    """A mutants.json under build/ listing these (file, line) mutants killed; its digest."""
    import hashlib
    import json

    data = json.dumps([{"id": f"m{i}", "file": f, "line": n, "op": "rel", "original": ">=",
                        "replacement": ">", "status": "killed"}
                       for i, (f, n) in enumerate(killed)], indent=1) + "\n"
    d = root / "build" / where
    d.mkdir(parents=True, exist_ok=True)
    (d / "mutants.json").write_text(data)
    return f"build/{where}", hashlib.sha256(data.encode()).hexdigest()


def test_a_survivor_leaves_only_on_a_later_records_own_list(tmp_path):
    """Found 2026-11-27: every run rewrote build/<point>/mutate/mutants.json
    (a --no-record run, another module's run), and the dossier removed survivors by
    whatever list was there. Only a later record's own list (its tools.mutants_sha256)
    removes one."""
    root = _study(tmp_path)
    _mut(root, "tiny_leaf", killed=8, survived=2, artifacts=["build/default/mutate"])
    site = [("hw/rtl/tiny_leaf.sv", 1), ("hw/rtl/tiny_leaf.sv", 2)]
    # the shared file of the last run says both were killed: no record's own list
    _listing(root, "default/mutate", site)
    _mut(root, "tiny_leaf", killed=2, survived=0, seed=7, artifacts=["build/default/mutate"])
    assert "| 2 | 2 survivor(s)" in _row(_audit(root), "tiny_leaf")
    # a later record whose own list (digest in the record) shows one of them killed
    art, digest = _listing(root, "default/mutate/runs/abc", site[:1])
    _mut(root, "tiny_leaf", killed=1, survived=0, seed=9, artifacts=[art],
         tools={"mutants_sha256": digest})
    assert "| 1 | 1 survivor(s)" in _row(_audit(root), "tiny_leaf")
    # a list that is not the record's (its digest differs) removes nothing
    art2, _ = _listing(root, "default/mutate/runs/def", site)
    _mut(root, "tiny_leaf", killed=2, survived=0, seed=11, artifacts=[art2],
         tools={"mutants_sha256": "0" * 64})
    assert "| 1 | 1 survivor(s)" in _row(_audit(root), "tiny_leaf")


def test_a_survivor_line_names_one_mutant_and_needs_its_reason(tmp_path):
    """Found 2026-11-27: a line keyed by file:line covered every mutant of that
    line, a new survivor at an old line number took the old state, and a bare `justified`
    counted. The change after the site keeps mutants apart; the plain form holds only for
    the one survivor of its line; `justified` needs its reason; a survivor whose source
    line no longer holds the changed text takes no state."""
    root = _study(tmp_path)
    two = ("seed 1, 12 of 40 mutants sampled; benches per mutated file: hw/rtl/tiny_leaf.sv: "
           "x; survived: hw/rtl/tiny_leaf.sv:1 [rel] `>=` -> `>` | hw/rtl/tiny_leaf.sv:1 "
           "[swap] `>=` -> `<=` | hw/rtl/tiny_leaf.sv:2 [rel] `>=` -> `>`")
    _mut(root, "tiny_leaf", killed=9, survived=3, note=two)
    dec = root / "decisions.md"

    def states(lines: str) -> str:
        dec.write_text("# Decisions\n\n## 2026-11-27: survivors\n\n" + lines)
        return _row(_audit(root), "tiny_leaf")

    # the plain form at a line with two survivors names neither; the one at line 2 is named
    assert "1 justified, 2 state not recorded" in states(
        "- survivor hw/rtl/tiny_leaf.sv:1: justified: harmless\n"
        "- survivor hw/rtl/tiny_leaf.sv:2: justified: harmless\n")
    # with the change, each mutant of line 1 has its own state
    assert "1 justified, 1 open, 1 state not recorded" in states(
        "- survivor hw/rtl/tiny_leaf.sv:1 [rel] `>=` -> `>`: justified: never reached\n"
        "- survivor hw/rtl/tiny_leaf.sv:1 [swap] `>=` -> `<=`: open: no bench orders them\n")
    # justified with no reason is no state
    assert "3 state not recorded" in states("- survivor hw/rtl/tiny_leaf.sv:2: justified\n")
    # the source line no longer holds the changed text: the old state is not carried
    leaf = root / "hw" / "rtl" / "tiny_leaf.sv"
    leaf.write_text(leaf.read_text().replace("(y >= a)", "(y)", 3))
    assert "justified" not in states(
        "- survivor hw/rtl/tiny_leaf.sv:2: justified: harmless\n").split("survivor(s)")[1]


def test_a_state_is_not_carried_to_a_line_that_no_longer_holds_the_change(tmp_path):
    (tmp_path / "hw" / "rtl").mkdir(parents=True)
    src = tmp_path / "hw" / "rtl" / "x.sv"
    src.write_text("module x;\n  assign y = a >= b;\nendmodule\n")
    desc = "hw/rtl/x.sv:2 [rel] `>=` -> `>`"
    line = "- survivor hw/rtl/x.sv:2: justified: a guard\n"
    assert dev.survivor_states(line, [desc], tmp_path) == {desc: "justified"}
    src.write_text("module x;\n  assign y = a;\nendmodule\n")  # edited under it
    assert dev.survivor_states(line, [desc], tmp_path) == {}


def test_the_browser_line_counts_survivors_of_earlier_fresh_runs(tmp_path):
    """Re-review of 2026-11-27: the module page showed the latest run's counts only, so a
    later small run with no survivor read as a clean testbench."""
    root = _study(tmp_path)
    _mut(root, "tiny_leaf", killed=8, survived=3)
    _mut(root, "tiny_leaf", killed=2, survived=0, seed=7)
    ev, _ = bev.collect(root, {"W": 8, "N": 4}, {"tiny_top", "tiny_leaf", "tiny_mid"},
                        check_stale=False)
    (text,) = [i.text for i in ev["tiny_leaf"].function if i.tier == "mutation"]
    assert text == "2 killed (+3 survivor(s) in earlier runs)"
