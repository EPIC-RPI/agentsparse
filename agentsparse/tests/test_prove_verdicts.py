"""What an ``asp prove`` verdict claims (fixes after an outside review).

- A proof under at least one assumption (the fairness pass's included) with no cover
  statement is ``vacuity_unchecked``, never ``proven``, and a gap (exit 3); one without
  assumptions is proven and says that reachability was not checked.
- Each proof lists and records the count of its assumptions; an assertion of another
  module its comment names is printed as named, not checked, and never counted.
- op_rd_probe's response assumption counts from the handshakes, so its counter bugs fail.
- Checker registers a reset does not define (state that survives ``!rst_n``) are flagged;
  the library's and the shell's property files (but the sequencer's, frozen, and
  ``op_wr_sr_gate_props.sv``) have none.
- A proof that timed out reads as not proven everywhere it is summarised: the verdict
  line, the record (``ok: false``), the regression's verdict line, ``asp next`` and the
  dossier's record health.

The expected values come from the fixtures' text (how many assume / cover statements they
hold, which register is reset), not from the code under test."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.flow import params
from agentsparse.flow.records import Recorder
from agentsparse.verify import prove

FIX = Path(__file__).parent / "fixtures" / "prove"
TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")

COUNTER = FIX / "ok" / "kept_counter.sv"
HEAD = """module kept_counter_props #(parameter int unsigned W = 1) (
    input logic clk, input logic rst_n, input logic in_valid, input logic in_ready,
    input logic in_keep, input logic [W-1:0] count);
  /* verilator lint_off PROCASSINIT */
  logic seen_q = 1'b0;
  /* verilator lint_on PROCASSINIT */
  logic [W-1:0] shadow_q;
  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) shadow_q <= '0;
    else if (in_valid && in_ready && in_keep) shadow_q <= shadow_q + 1'b1;
  end
"""
TAIL = "endmodule\nbind kept_counter kept_counter_props #(.W($bits(count))) u_props (.*);\n"


def _props(tmp: Path, body: str, extra: str = "") -> prove.PropFile:
    p = tmp / "kept_counter_props.sv"
    p.write_text("// prove: timeout=60\n" + HEAD + body + TAIL + extra)
    return prove.parse(p)


def _one(tmp: Path, body: str, extra: str = "", **kw) -> prove.Proof:
    return prove.prove_one("kept_counter", _props(tmp, body, extra), [COUNTER], [FIX], {},
                           tmp / "proof", timeout=kw.pop("timeout", 60), **kw)


ASSERT = "  always_comb if (seen_q && rst_n) a_count : assert (count == shadow_q);\n"
ASSUME = "  always_comb if (seen_q && rst_n) m_keep : assume (in_keep);\n"
COVER = ("  always_comb if (seen_q && rst_n) c_kept : cover (in_valid && in_ready "
         "&& in_keep);\n")


# --- 1. the vacuity rule ------------------------------------------------------------------


@needs_sby
def test_assumptions_without_a_cover_are_not_proven(tmp_path):
    """One assume, no cover: the assertions hold, but nothing shows the assumption leaves
    any behaviour; the verdict says so and the record carries no ``proven``."""
    pr = _one(tmp_path, ASSERT + ASSUME)
    assert pr.status == "vacuity_unchecked", pr  # was "proven" ("vacuity was not checked")
    assert "vacuity unchecked" in pr.detail and "not proven" in pr.detail
    assert [a["name"] for a in pr.assumptions] == ["u_props.m_keep"]
    root = _tiny_root(tmp_path)
    rec = Recorder(root, {})
    prove.record_proofs(rec, [pr], TOOLS)
    r = results.load(root)[-1]
    m = {k: v["value"] for k, v in r["metrics"].items()}
    assert (m["proven"], m["vacuity_unchecked"], m["assumptions"]) == (0, 1, 1)
    assert prove.record_verdict(r) == "vacuity_unchecked"
    assert r["note"].startswith("vacuity_unchecked:")


@needs_sby
def test_the_same_proof_with_a_cover_is_proven(tmp_path):
    pr = _one(tmp_path, ASSERT + ASSUME + COVER)
    assert pr.status == "proven" and "1 cover statement(s) reached" in pr.detail, pr


@needs_sby
def test_no_assumption_needs_no_cover(tmp_path):
    """Without assumptions nothing restricts the inputs: proven, and the verdict says that
    reachability was not checked (the generated reset assumption is not counted)."""
    pr = _one(tmp_path, ASSERT)
    assert pr.status == "proven", pr
    assert pr.assumptions == []
    assert "no assumption restricts the inputs" in pr.detail
    assert "whether the asserted behaviour is reachable was not checked" in pr.detail
    assert "every input sequence is checked" not in pr.detail


FAIR_ONLY = ("`ifdef ASP_PROVE_FAIR\n  always_comb if (seen_q && rst_n) m_fair_only : "
             "assume (in_keep);\n  always_comb if (seen_q && rst_n) a_w : "
             "assert (1'b1 || in_valid);\n`endif\n")


@needs_sby
def test_an_assumption_of_the_fairness_pass_alone_without_a_cover_is_not_proven(tmp_path):
    """The first pass has no assumption (proven); the fairness pass (the file has an
    ASP_PROVE_FAIR block, so it runs) adds one and has no cover: the verdict as a whole
    is vacuity_unchecked, not "bounded acceptance proven with fair sinks"."""
    pr = _one(tmp_path, ASSERT + FAIR_ONLY)
    assert pr.fair == "vacuity_unchecked", pr
    assert pr.status == "vacuity_unchecked", pr
    assert "u_props.m_fair_only" in [a["name"] for a in pr.assumptions]


def test_an_old_proven_record_without_a_cover_reads_as_vacuity_unchecked():
    """Records written before the rule have no assumption count: proven with 0 covers
    reached cannot be told from a vacuous proof (the review's spa_frames record)."""
    old = {"tier": "formal", "metrics": {"proven": {"value": 1, "unit": "count"},
                                         "unknown": {"value": 0, "unit": "count"},
                                         "covers_reached": {"value": 0, "unit": "count"}}}
    assert prove.record_verdict(old) == "vacuity_unchecked"
    old["metrics"]["covers_reached"]["value"] = 4
    assert prove.record_verdict(old) == "proven"
    equiv = {"tier": "formal", "metrics": {"proven": {"value": 1, "unit": "count"}}}
    assert prove.record_verdict(equiv) == "proven"  # asp equiv: no cover count
    # a record written under the rule (it counts assumptions): proven with no cover and
    # no assumption stays proven; the old-record reading applies to old records only
    new = {"tier": "formal", "metrics": {k: {"value": v, "unit": "count"} for k, v in (
        ("proven", 1), ("vacuity_unchecked", 0), ("unknown", 0), ("covers_reached", 0),
        ("assumptions", 0))}}
    assert prove.record_verdict(new) == "proven"


# --- 2. assumptions, and the assertions their comments name (not checked) ---------------


def _assume_at(path: Path, line: int, name: str) -> dict[str, str]:
    return {"name": name, "where": f"{path.name}:{line}", "file": str(path),
            "lines": f"{line}-{line}", "by": "", "by_status": ""}


def test_assumptions_name_assertions_by_comment_and_nothing_is_counted_as_discharged(
        tmp_path):
    a = tmp_path / "leaf_props.sv"
    a.write_text("module leaf_props;\n  always_comb a_busy_rise : assert (1);\nendmodule\n")
    b = tmp_path / "top_props.sv"
    b.write_text("module top_props;\n"
                 "  always_comb m_one : assume (1);  // leaf.a_busy_rise\n"
                 "  always_comb m_two : assume (1);  // a_busy_rise\n"
                 "  always_comb m_three : assume (1);  // leaf: run_start (prose, no label)\n"
                 "  always_comb m_four : assume (1);\nendmodule\n")
    files = [prove.parse(a), prove.parse(b)]
    index = prove.assertion_index(files)
    assert index == {"leaf": {"a_busy_rise": 2}, "top": {}}

    def run(leaf_status: str | None) -> prove.Proof:
        top = prove.Proof("top", "default", "proven",
                          assumptions=[_assume_at(b, i, f"m_{n}") for i, n in
                                       ((2, "one"), (3, "two"), (4, "three"), (5, "four"))])
        others = [prove.Proof("leaf", "default", leaf_status)] if leaf_status else []
        prove.comment_names([top, *others], index, {"leaf": a, "top": b})
        return top

    top = run("proven")
    assert [x["by"].split(" ")[0] for x in top.assumptions] == \
        ["leaf.a_busy_rise", "leaf.a_busy_rise", "", ""]
    note = prove.assumption_note(top)
    assert "4 assumption(s)" in note and "named by comment" in note and "not checked" in note
    assert "discharged" not in note  # a name is not a discharge (assert (1) here)
    assert "that module unknown" in prove.assumption_note(run("unknown"))
    assert run(None).assumptions[0]["by_status"] == "not run"


@needs_sby
def test_records_count_assumptions_but_never_discharges(tmp_path):
    pr = _one(tmp_path, ASSERT + ASSUME + COVER)
    rec = Recorder(_tiny_root(tmp_path), {})
    prove.record_proofs(rec, [pr], TOOLS)
    m = results.load(_tiny_root(tmp_path))[-1]["metrics"]
    assert m["assumptions"]["value"] == 1 and m["checker_regs_unreset"]["value"] == 0
    assert not [k for k in m if "discharg" in k]


@needs_sby
def test_a_vacuity_unchecked_proof_is_a_gap_and_asp_next_says_add_covers(tmp_path):
    """run() lists it with the proofs without a verdict (asp prove exits 3, not 0), and
    asp next gives the add-a-cover step for its record."""
    from agentsparse.guide import advice
    from agentsparse.guide import state as gstate

    root = _tiny_root(tmp_path)
    (root / "hw" / "fv" / "kept_counter_props.sv").write_text(
        "// prove: timeout=60\n" + HEAD + ASSERT + ASSUME + TAIL)
    out = prove.run(root, echo=None, recorder=Recorder(root, params.effective(root)))
    assert out["unknown"] == ["kept_counter [default] (vacuity_unchecked)"], out
    assert out["ok"]
    from agentsparse import exits

    assert exits.code(out["ok"], bool(out["unknown"])) == exits.GAPS
    steps = advice._evidence(gstate.read(root, lint=False))
    assert any("no cover shows to be satisfiable" in s.title for s in steps), \
        [s.title for s in steps]


# --- 3. checker state a reset does not define --------------------------------------------

STATE = """  logic took_q = 1'b0;  // a transfer was seen
  logic v_q = 1'b0;  // in_valid last cycle (a copy: it needs no reset)
  logic [2:0] h_q = '0;  // in_valid of the last three cycles (a delay line)
  always_ff @(posedge clk) begin
    v_q <= in_valid;
    h_q <= {h_q[1:0], in_valid};
    {RESET}if (in_valid && in_ready) took_q <= 1'b1;
  end
  always_comb if (rst_n) a_took : assert (!took_q || seen_q || v_q || h_q[2]);
"""


@needs_sby
@pytest.mark.parametrize("reset,flagged", [("", ["took_q"]),
                                           ("if (!rst_n) took_q <= 1'b0; else ", [])])
def test_checker_state_that_survives_a_reset_is_flagged(tmp_path, reset, flagged):
    pr = _one(tmp_path, ASSERT + COVER + STATE.replace("{RESET}", reset))
    assert pr.status == "proven", pr
    assert "checker state" not in pr.detail or flagged
    assert [u.split(" ")[0].split(".")[-1] for u in pr.unreset] == flagged
    if flagged:
        assert "checker state a reset does not define: u_props.took_q" in pr.detail


# the library's checkers are checked where the library is proven (one run of each proof):
# tests/test_verify_prove.py::test_library_modules_are_proven


SHELL = ("op_eng_sr_gate", "op_rd_probe", "op_wr_adapter", "op_wr_sr_gate")


@needs_sby
@pytest.mark.parametrize("module", SHELL)
def test_shell_checkers_reset_their_state_and_prove(module, tmp_path):
    lines: list[str] = []
    out = prove.run(harness="operator", module=module, echo=lines.append, workdir=tmp_path,
                    timeout=200)
    # the header names the budget the proof runs under: the file's '// prove:' line
    pragma = next((ln for ln in prove.parse(prove.harness_props("operator")[0][0].path.parent
                                            / f"{module}_props.sv").path.read_text()
                   .splitlines() if "engine=smtbmc" in ln), None)
    assert ("engine smtbmc" in lines[0]) == (pragma is not None), lines[0]
    assert out["ok"] and not out["unknown"], out["proofs"]
    assert [p["status"] for p in out["proofs"]] == ["proven"]
    assert out["proofs"][0]["unreset"] == []


@needs_sby
@pytest.mark.parametrize("old,new", [
    ("back_d   = back_q - W'(burst_end);", "back_d   = back_q - W'(beat);"),  # per beat
    ("issue_d  = issue_q - W'(issue);", "issue_d  = issue_q;"),  # requests never counted
])
def test_rd_probe_counter_bugs_give_a_counterexample(old, new, tmp_path):
    """The response assumption counts from the handshakes, not from the reader's own
    counters, so a counter bug cannot make the environment fit it."""
    from agentsparse.harness.operator.tb import seq as seq_tb

    src = seq_tb.sources("op_rd_probe")
    rtl = next(s for s in src if Path(s).name == "op_rd_probe.sv")
    text = Path(rtl).read_text()
    assert old in text
    bad = tmp_path / "rtl" / "op_rd_probe.sv"
    bad.parent.mkdir()
    bad.write_text(text.replace(old, new))
    files, _, inc = prove.harness_props("operator")
    pf = next(f for f in files if f.module == "op_rd_probe")
    pr = prove.prove_one("op_rd_probe", pf, [bad if s == rtl else s for s in src], inc, {},
                         tmp_path / "proof", budget=prove.Budget(engine="smtbmc", depth=12,
                                                                 timeout=200))
    assert pr.status == "counterexample", pr
    assert any(f.endswith("a_owed") for f in pr.failed), pr.failed


# --- 5. a proof that timed out is never read as passed -----------------------------------

DEEP = ("  logic [31:0] n_q;\n"
        "  always_ff @(posedge clk) if (!rst_n) n_q <= '0; else n_q <= n_q + 1'b1;\n"
        "  always_comb if (seen_q && rst_n) a_far : assert (n_q != 32'hFFFF_FFF0);\n")


def _tiny_root(tmp_path: Path) -> Path:
    root = tmp_path / "tiny"
    if root.is_dir():
        return root
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "hw" / "fv").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "tiny"\nvisibility = "open"\nflavor = "rtl"\ntop = "kept_counter"\n'
        'package = "0"\n\n[target]\nclk_mhz = 300\n\n[harness]\nname = "none"\n'
        'baseline = "none"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"COUNT_W": 8}\n\nfrom agentsparse.flow.params import finalize  # noqa\n\n'
        "finalize(globals())\n")
    (root / "brief.md").write_text("# tiny\n")
    shutil.copy(COUNTER, root / "hw" / "rtl")
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s"],
                   cwd=root, check=True)
    return root


@needs_sby
def test_a_timed_out_proof_is_not_a_pass_anywhere(tmp_path, monkeypatch):
    """A 32-bit counter that reaches a bad value only after 2^32 - 16 cycles: bmc finds
    nothing within the depth, pdr cannot finish in 2 s. Every summary says not proven."""
    from types import SimpleNamespace

    from agentsparse.dossier.report import Builder
    from agentsparse.flow import regress

    root = _tiny_root(tmp_path)
    (root / "hw" / "fv" / "kept_counter_props.sv").write_text(
        "// prove: timeout=2 depth=8\n" + HEAD + DEEP + COVER + TAIL)
    lines: list[str] = []
    out = prove.run(root, echo=lines.append, recorder=Recorder(root, params.effective(root)))
    p = out["proofs"][0]
    assert p["status"] == "unknown" and "TIMEOUT" in p["detail"], p
    assert out["unknown"] == ["kept_counter [default]"]  # exit 3 (cmd_prove), never 0
    assert any(ln.startswith("  UNKNOWN") for ln in lines)
    r = next(r for r in results.load(root) if r["tier"] == "formal")
    assert r["ok"] is False, r  # was ok: true ("not a counterexample")
    assert r["metrics"]["proven"]["value"] == 0
    assert "0 proven" in lines[-1] and "1 unknown (no verdict)" in lines[-1]
    assert prove.record_verdict(r) == "unknown"
    # an older record of the same verdict, stamped ok: true, reads as not passed too
    old = results.record(root, link="function", tier="formal", ok=True, unit="kept_counter",
                         metrics={"proven": (0, "count"), "counterexample": (0, "count"),
                                  "unknown": (1, "count")}, tools={"sby": "SBY"})
    results.append(root, old)
    # the regression: a gap named NOT PROVEN, never a plain pass
    monkeypatch.setattr(prove, "run", lambda *a, **k: out)
    step = regress.Step("prove")
    regress.Run.step_prove(SimpleNamespace(root=root, overrides={}, unit=None, incdirs=[],
                                           flavor="rtl", rec=None), step)
    assert step.status == "partial" and "NOT PROVEN" in step.data["gap"]
    # the dossier: neither record is ok evidence; record health names them
    b = Builder(root, lint=False)
    ok_ids = {x["id"] for x in b.ok}
    assert r["id"] not in ok_ids and old["id"] not in ok_ids
    assert any("gave no verdict" in n and "2 `formal` record(s)" in n
               for n in b.violation_notes), b.violation_notes
    # asp next: the proof-budget step, not "run the proofs" as if they had passed
    from agentsparse.guide import advice
    from agentsparse.guide import state as gstate

    st = gstate.read(root, lint=False)
    assert not [x for x in st.failed if x["tier"] == "formal"]  # not "a run that broke"
    steps = advice._evidence(st)  # the evidence steps (the brief here is a stub)
    assert any("ended unknown" in s.title for s in steps), [s.title for s in steps]
    # the one pass rule (results.query.passed): select(ok=True), retract listings
    from agentsparse.results import cli as rcli
    from agentsparse.results import query

    assert not query.passed(old) and query.failure(old) == "formal: no verdict (unknown)"
    assert old["id"] not in {x["id"] for x in results.select(results.load(root), ok=True)}
    assert old["id"] in {x["id"] for x in results.select(results.load(root), ok=False)}
    assert "FAILED (formal: no verdict (unknown); stamped ok: true)" in rcli._line(old, old["id"])
    # asp doc: the verdict, never the first three metric names
    from agentsparse.browser import evidence as bev

    for rec in (r, old):
        tier, text = bev._function_text(rec)
        assert tier == "formal" and text.startswith("NOT PROVEN (no verdict"), text
    # page 1: the health line names them
    from agentsparse import dossier

    page = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "2 proof(s) without a verdict (formal: NOT PROVEN)" in page, page[:1500]


def _formal(root: Path, **counts: int) -> dict:
    rec = results.record(root, link="function", tier="formal", ok=True, unit="kept_counter",
                         metrics={k: (v, "count") for k, v in counts.items()},
                         tools={"sby": "SBY"})
    results.append(root, rec)
    return rec


def test_a_vacuity_unchecked_record_passes_but_is_never_shown_as_proven(tmp_path):
    """select(ok=True) keeps it (the proof finished and its assertions hold under its
    assumptions: ok true, as written); every reader that shows a verdict says vacuity
    unchecked, and an old record stamped proven with no cover is shown as such."""
    from agentsparse import dossier
    from agentsparse.browser import evidence as bev
    from agentsparse.dossier.report import Builder
    from agentsparse.results import query

    root = _tiny_root(tmp_path)
    new = _formal(root, proven=0, vacuity_unchecked=1, counterexample=0, unknown=0,
                  covers_reached=0, assumptions=5)
    old = _formal(root, proven=1, counterexample=0, unknown=0, covers_reached=0)  # spa_frames
    for rec in (new, old):
        assert query.passed(rec) and query.formal_verdict(rec) == "vacuity_unchecked"
        assert bev._function_text(rec)[1].startswith("NOT PROVEN (vacuity unchecked")
    b = Builder(root, lint=False)
    shown = {x["id"]: x for x in b.ok}
    m = shown[old["id"]]["metrics"]
    assert (m["proven"]["value"], m["vacuity_unchecked"]["value"]) == (0, 1)
    assert any("2 `formal` record(s) hold under assumptions" in n for n in b.violation_notes)
    page = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "2 vacuity unchecked (formal: NOT PROVEN)" in page


# --- the depth a bounded check completed, from its log (lines copied from sby logs) --------

BMC3_LOG = """\
SBY 18:49:01 [proof_bmc] engine_0: Params: FramesMax = 40. Start = 0. ConfLimit = 0.
SBY 18:49:01 [proof_bmc] engine_0: 0 + : Var =       1. Cla =        0.
SBY 18:49:01 [proof_bmc] engine_0: 1 + : Var =    1552. Cla =     2851.
SBY 18:52:47 [proof_bmc] engine_0: 5 + : Var =  280184. Cla =   786512.
SBY 19:12:57 [proof_bmc] engine_0: 7 + : Var =  402266. Cla =  1142416.
SBY 19:18:56 [proof_bmc] Reached TIMEOUT (1800 seconds). Terminating all
SBY 19:18:56 [proof_bmc] DONE (TIMEOUT, rc=8)
"""
SMT_LOG = """\
SBY 20:35:46 [proof_bmc] engine_0: ##   0:00:00  Checking assertions in step 0..
SBY 20:35:46 [proof_bmc] engine_0: ##   0:00:00  Checking assertions in step 1..
SBY 20:35:46 [proof_bmc] engine_0: ##   0:00:00  Checking assertions in step 2..
SBY 20:35:46 [proof_bmc] engine_0: ##   0:00:00  Checking assertions in step 3..
SBY 20:35:50 [proof_bmc] Reached TIMEOUT (4 seconds). Terminating all subprocesses.
SBY 20:35:50 [proof_bmc] DONE (TIMEOUT, rc=8)
"""


@pytest.mark.parametrize("log,status,want", [
    (BMC3_LOG, "TIMEOUT", 8),  # frames 0 .. 7 finished ("7 + :" is printed when 7 is done)
    (SMT_LOG, "TIMEOUT", 3),  # steps 0 .. 2 finished; step 3 was started, not finished
    ("SBY 20:35:50 [proof_bmc] DONE (TIMEOUT, rc=8)\n", "TIMEOUT", 0),  # nothing to read
    (SMT_LOG, "PASS", 40),  # a pass reached what was asked
])
def test_the_depth_a_bounded_check_completed(tmp_path, log, status, want):
    f = tmp_path / "logfile.txt"
    f.write_text(log)
    got = prove.bmc_reached({"status": status, "log": str(f)}, 40)
    assert got == want
    text = prove.bound_text(status, got, 40)
    if status == "PASS":
        assert text == "no counterexample within 40 cycles (bmc PASS)"
    elif want:
        assert f"after {want} of the 40 cycles asked" in text and "within 40" not in text
    else:
        assert text == "bmc TIMEOUT: no depth completed (of 40 asked)"


def test_asp_doc_shows_a_vacuity_unchecked_proof_as_a_gap_not_as_ok(tmp_path):
    """The browser's evidence item: not ok (no ok styling), not failed, marked not proven;
    a proven record of the same module is ok."""
    from agentsparse.browser import evidence as bev

    root = _tiny_root(tmp_path)
    vac = _formal(root, proven=0, vacuity_unchecked=1, counterexample=0, unknown=0,
                  covers_reached=0, assumptions=2)
    ev, _ = bev.collect(root, {}, {"kept_counter"}, check_stale=False)
    item = next(i for i in ev["kept_counter"].function if i.full_id == vac["id"])
    assert item.ok is False and item.gap == "not proven", item
    assert item.text.startswith("NOT PROVEN (vacuity unchecked")
    # a proven record in a group of its own (another variant; two records of one group in
    # the same second are ordered by their random id)
    good = results.record(root, link="function", tier="formal", ok=True, unit="kept_counter",
                          variant="b", tools={"sby": "SBY"}, metrics={
                              k: (v, "count") for k, v in (
                                  ("proven", 1), ("vacuity_unchecked", 0),
                                  ("counterexample", 0), ("unknown", 0),
                                  ("covers_reached", 3), ("assumptions", 2))})
    results.append(root, good)
    ev, _ = bev.collect(root, {}, {"kept_counter"}, check_stale=False)
    item = next(i for i in ev["kept_counter"].function if i.full_id == good["id"])
    assert item.ok and not item.gap and item.text == "proven", item
