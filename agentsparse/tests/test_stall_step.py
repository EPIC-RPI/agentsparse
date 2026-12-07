"""The stall step of `asp regress` without a simulator: `[stall]` read and checked, where
the step sits in the hls order (and that a study without `[stall]` plans exactly the steps
it planned before), the case files the C testbench writes, a producer's order, the
one-line headline a failed check leaves in its record, what the record's `[stall]` keys
stale, and how `asp next` and the dossier show a failed stall record. The runs on
Verilator are in test_stall_step_sim.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentsparse import dossier, guide, results
from agentsparse.dossier import staleness
from agentsparse.flow import hls, regress
from agentsparse.harness.stall import bench, report, run, step
from agentsparse.harness.stall.ports import StallError

STUDY = """[study]
name = "g"
flavor = "{flavor}"
top = "pt"
[target]
clk_mhz = 300
part = "xcu280-fsvh2892-2L-e"
"""
CONFIG = """PARAMS = {"G": 4}


def derive(p):
    return {}


from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
"""


def hls_study(tmp_path: Path, extra: str = "", flavor: str = "hls") -> Path:
    root = tmp_path / "g"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "hls" / "gen").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY.format(flavor=flavor) + extra)
    (root / "model" / "config.py").write_text(CONFIG)
    return root


CANNED = Path(__file__).parent / "data" / "stall" / "canned"
G = 4  # the canned pair's group size


def make(tmp_path: Path, top: str, extra: str = "", want_bad: bool = False) -> Path:
    """The study, its "generated" RTL (``top`` of cn_pair.v as ``pt_gen_pt``) exported as
    the hls step exports csynth's, and one case of stall vectors."""
    root = hls_study(tmp_path, extra)
    (root / "hw" / "hls" / "pt.cpp").write_text("void pt() {}\n")
    (root / "hw" / "hls" / "gen" / "params.h").write_text("// GENERATED\n#define G 4\n")
    build = root / "build" / "default"
    sol = build / "hls" / "proj_pt" / "sol" / "syn" / "verilog"
    sol.mkdir(parents=True)
    (sol / "pt_gen_pt.v").write_text((CANNED / "cn_pair.v").read_text().replace(
        f"module {top} (", "module pt_gen_pt ("))
    (sol / "pt_gen_cn_fifo.v").write_text((CANNED / "cn_fifo.v").read_text())
    hls.export_rtl(root, "pt", build, root / "hw" / "hls" / "gen", "xcu280-fsvh2892-2L-e",
                   300, "2023.2")
    case = build / "vectors" / "stall" / "c1"
    case.mkdir(parents=True)
    a = [(7 * i + 3) & 0xFFFF for i in range(4 * G)]
    b = [(5 * i + 1) & 0xFFFF for i in range(4 * G)]
    o = [(3 * x + y) & 0xFFFFFFFF for x, y in zip(a, b, strict=True)]
    if want_bad:
        o[5] ^= 1
    for name, ws in (("a", a), ("b", b), ("out", o)):  # "out": the C name of out_r
        (case / f"{name}.hex").write_text("".join(f"{w:x}\n" for w in ws))
    (case / "groups.scalar").write_text("4\n")
    return root


def regress_stall(root: Path) -> tuple[dict, list[dict]]:
    out = regress.Run(root, through="stall", only=["stall"], echo=None).run()
    recs = [json.loads(ln) for ln in (root / "results" / "records.jsonl").read_text()
            .splitlines()]
    return out, recs


# the hls flavor's steps before the stall step existed, through each --through
BEFORE = {
    "sim_rtl": ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl"],
    "synth_fpga": ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "prove",
                   "synth_fpga"],
    "cosim": ["mirror", "golden", "lint", "sim_c", "hls", "sim_rtl", "cosim"],
}


def test_a_study_without_stall_plans_the_steps_it_planned_before(tmp_path):
    root = hls_study(tmp_path)
    for through, names in BEFORE.items():
        assert regress.Run(root, through=through, record=False, echo=None).planned() == names
    with pytest.raises(regress.FlowError, match="not a step"):
        regress.Run(root, through="nonesuch", record=False, echo=None)


def test_the_stall_step_comes_after_hls_and_before_sim_rtl(tmp_path):
    root = hls_study(tmp_path, '[stall]\nseeds = [1, 2]\n')
    names = regress.Run(root, through="sim_rtl", record=False, echo=None).planned()
    assert names == ["mirror", "golden", "lint", "sim_c", "hls", "stall", "sim_rtl"]
    run_ = regress.Run(root, through="stall", record=False, echo=None)
    assert run_.planned()[-2:] == ["hls", "stall"] and callable(run_.step_function("stall"))
    assert run_.stall["seeds"] == [1, 2] and run_.stall["stall"] == 0.3


def test_stall_in_an_rtl_study_and_unknown_keys_are_refused(tmp_path):
    root = hls_study(tmp_path / "a", "[stall]\nstall = 0.2\n", flavor="rtl")
    with pytest.raises(regress.FlowError, match="hls flavor"):
        regress.Run(root, record=False, echo=None)
    root = hls_study(tmp_path / "b", "[stall]\nstal = 0.2\n")
    with pytest.raises(regress.FlowError, match="does not know stal"):
        regress.Run(root, record=False, echo=None)


def test_config_reads_every_key_and_both_producer_forms():
    cfg = step.config({"stall": 0.5, "seeds": [3], "producers": [
        ["a", "b"], {"streams": ["c", "d"], "order": "o.txt", "depth": 0}],
        "scalars": {"n": 4},
        "streams": {"x": "x_s"}, "cases": ["big"]})
    assert cfg["producers"] == [{"streams": ["a", "b"], "order": None, "depth": 2},
                                {"streams": ["c", "d"], "order": "o.txt", "depth": 0}]
    assert cfg["watchdog"] == 2000 and cfg["calls"] == 1 and cfg["cases"] == ["big"]
    for bad in ({"seeds": 1}, {"producers": [["a"]]}, {"producers": "a,b"},
                {"producers": [{"streams": ["a", "b"], "depth": -1}]},
                {"scalars": {"n": "4"}}, {"calls": 0}, {"stall": True}):
        with pytest.raises(StallError):
            step.config(bad)


def test_cases_and_their_files_as_the_testbench_writes_them(tmp_path):
    vec = tmp_path / "vectors"
    for c in ("small", "big", "other"):
        (vec / "stall" / c).mkdir(parents=True)
    (vec / "cases.txt").write_text("big\nsmall\n")
    assert [p.name for p in step.cases(vec, None)] == ["big", "small", "other"]
    assert [p.name for p in step.cases(vec, ["small"])] == ["small"]
    with pytest.raises(StallError, match="no stall vectors for huge"):
        step.cases(vec, ["huge"])
    case = vec / "stall" / "big"
    for n in ("a", "kv_s", "out"):
        (case / f"{n}.hex").write_text("1\n")
    (case / "frames.scalar").write_text("8\n")
    cfg = step.config({"streams": {"kv": "kv_s"}, "scalars": {"frames": 1, "n": 5}})
    streams, scalars = step.case_inputs(case, cfg)
    assert set(streams) == {"a", "kv", "out"} and streams["kv"].name == "kv_s.hex"
    assert scalars == {"frames": 8, "n": 5}  # the testbench's value wins over the default
    with pytest.raises(StallError, match="NO_VECTORS|wrote no stall vectors"):
        step.check_point(tmp_path, tmp_path, "t", tmp_path / "none", tmp_path / "o",
                         step.config({}))


SP = {"streams": [{"name": "a", "dir": "in"}, {"name": "b", "dir": "in"},
                  {"name": "out_r", "dir": "out"}]}


def test_a_producer_takes_turns_call_by_call_or_follows_its_order_file(tmp_path):
    p = run.producers_for(SP, [(["b", "a"], None)], {"a": [3, 4], "b": [1, 3]}, 2, tmp_path)
    assert p[0]["streams"] == ["a", "b"] and p[0]["total"] == 7
    # call 1: a a a and b once, in turn; call 2: a once and b twice: never across calls
    assert Path(p[0]["file"]).read_text().split() == ["0", "1", "0", "0", "0", "1", "1"]
    order = tmp_path / "o.txt"
    order.write_text("a\na\nb\n")  # one call's order, repeated for each call
    p = run.producers_for(SP, [(["a", "b"], order)], {"a": [2, 4], "b": [1, 2]}, 2, tmp_path)
    assert Path(p[0]["file"]).read_text().split() == ["0", "0", "1"] * 2
    order.write_text("a\nb\n")
    with pytest.raises(StallError, match="names each stream a 1, b 1 times"):
        run.producers_for(SP, [(["a", "b"], order)], {"a": [2], "b": [1]}, 1, tmp_path)
    with pytest.raises(StallError, match="not an input stream"):
        run.producers_for(SP, [(["a", "out"], None)], {"a": [1], "out_r": [1]}, 1, tmp_path)
    with pytest.raises(StallError, match="in two producers"):
        run.producers_for({"streams": SP["streams"] + [{"name": "c", "dir": "in"}]},
                          [(["a", "b"], None), (["b", "c"], None)],
                          {"a": [1], "b": [1], "c": [1]}, 1, tmp_path)
    assert run.parse_producer("a,b:o.txt") == (["a", "b"], Path("o.txt"), 2)
    assert run.parse_producer("a,b@0") == (["a", "b"], None, 0)
    assert run.parse_producer("a,b:o.txt@8") == (["a", "b"], Path("o.txt"), 8)
    for bad in ("a", "a,b@x", "a,b:"):
        with pytest.raises(StallError):
            run.parse_producer(bad)


def test_an_order_that_takes_a_word_of_the_next_call_early_is_refused(tmp_path):
    """Two calls of a 2 + 1 words each: the totals are right, but the second word of b
    comes before call 1 is through; the bench releases a call's words only with the call,
    so the run would read as the design's deadlock."""
    order = tmp_path / "o.txt"
    order.write_text("a\nb\nb\na\na\na\n")
    with pytest.raises(StallError, match="words 1..3 are call 1's and name a 1, b 2"):
        run.producers_for(SP, [(["a", "b"], order)], {"a": [2, 4], "b": [1, 2]}, 2,
                          tmp_path)
    order.write_text("a\na\nb\na\nb\na\n")  # call by call: accepted
    p = run.producers_for(SP, [(["a", "b"], order)], {"a": [2, 4], "b": [1, 2]}, 2,
                          tmp_path)
    assert p[0]["depth"] == run.PRODUCER_DEPTH


def test_stalls_are_drawn_once_for_the_whole_producer():
    """The producer's streams share one stall draw (its first stream's), so a stall
    withholds the producer, not one of its streams; the task side draws none."""
    sp = {"top": "t", "clock": "ap_clk", "reset": None, "control": {"style": "none"},
          "streams": [{"name": n, "dir": "in", "dialect": "ap_fifo", "width": 8,
                       "data": [f"{n}_dout"], "valid": f"{n}_empty_n", "ready": f"{n}_read"}
                      for n in ("a", "b")] + [
              {"name": "o", "dir": "out", "dialect": "ap_fifo", "width": 8,
               "data": ["o_din"], "valid": "o_write", "ready": "o_full_n"}]}
    widths = {p: w for s in sp["streams"] for p, w in ((s["data"][0], 8), (s["valid"], 1),
                                                        (s["ready"], 1))}
    widths["ap_clk"] = 1
    for depth in (0, 2):
        sv = bench.generate(sp, widths, {"a": 2, "b": 2, "o": 2},
                            {"a": "a.hex", "b": "b.hex", "o": "o.hex"}, {}, [],
                            producers=[{"members": [0, 1], "file": "p.hex", "total": 4,
                                        "depth": depth}])
        assert "wire asp_gap_1 = asp_gap_0;" in sv, depth  # b takes a's draw
        assert "asp_stall(asp_rng_1" not in sv, depth
        if depth:
            assert "assign asp_put_1 = asp_can_1 && !asp_gap_0;" in sv
            assert "asp_v_0 <= asp_w_0 + (asp_put_0 ? 1 : 0) > asp_n_0" in sv


def _failed_record() -> dict:
    s = {"kv_s": {"dir": "in", "beats": 4, "total": 82, "waits": "ready",
                  "last_handshake": 18},
         "sum_s": {"dir": "out", "beats": 0, "total": 8, "waits": "valid",
                   "last_handshake": -1}}
    fifos = [{"path": "val_s_U", "full": True, "empty": False, "count": 2},
             {"path": "score_s_U", "full": False, "empty": True, "count": 0},
             {"path": "frames_c_U", "full": False, "empty": True, "count": 0}]
    return {"runs": [{"verdict": "deadlock", "rate": 0.0, "seed": 1, "streams": s,
                      "fifos": fifos}],
            "fifos": [{"path": "val_s_U", "depth": 2}, {"path": "score_s_U", "depth": 2},
                      {"path": "frames_c_U", "depth": 2, "scalar": True}]}


def test_the_headline_names_what_waits_and_the_full_fifo():
    line = report.headline(_failed_record())
    assert line.startswith("DEADLOCK at stall 0.00 seed 1")
    assert "kv_s 4/82 ready" in line and "sum_s 0/8 valid" in line
    assert "FULL FIFO val_s_U (2 of 2) beside EMPTY score_s_U" in line
    assert "frames_c_U" not in line  # a scalar copy is no data channel


def test_stall_keys_stale_only_stall_records_and_harness_keys_do_not_stale_them():
    stall = {"harness": "stall", "link": "function", "tier": "sim_rtl", "role": "candidate"}
    other = {"harness": "none", "link": "function", "tier": "sim_rtl", "role": "candidate"}
    for key in ("stall", "seeds", "producers", "watchdog"):
        assert staleness.STUDY_KEYS[("stall", key)](stall)
        assert not staleness.STUDY_KEYS[("stall", key)](other)
    assert not staleness.STUDY_KEYS[("harness", "name")](stall)
    assert staleness.STUDY_KEYS[("harness", "name")]({**other, "harness": "stream"})


def _study_with_a_failed_stall_record(tmp_path):
    from test_guide import make_study

    root = make_study(tmp_path)
    note = ("1 of 3 case(s) failed. Case edge: DEADLOCK at stall 0.00 seed 1; waiting: "
            "kv_s 4/82 ready; FULL FIFO val_s_U (2 of 2) beside EMPTY score_s_U")
    rec = results.record(root, link="function", tier="sim_rtl", ok=False, harness="stall",
                         metrics={"deadlock_free": (False, "bool"), "runs": (9, "count"),
                                  "stall_p": (0.3, "fraction")},
                         tools={"stall_bench": "5"}, params={"W": 8, "N": 4},
                         role="candidate", unit="tiny_top", note=note)
    results.append(root, rec)
    return root, rec


def test_asp_next_and_the_dossier_show_a_failed_stall_record_with_its_fifo(tmp_path):
    root, rec = _study_with_a_failed_stall_record(tmp_path)
    state = guide.read(root, lint=False)
    assert [r["id"] for r in state.failed] == [rec["id"]]
    s = next(s for s in guide.steps(state) if "failed (ok: false)" in s.title)
    assert "FULL FIFO val_s_U (2 of 2)" in s.why and rec["id"].rsplit("-", 1)[1] in s.why
    text = dossier.markdown(dossier.build(root, lint=False).audit)
    health = text.split("Record health", 1)[1]
    assert "stall check" in health and "FULL FIFO val_s_U (2 of 2)" in health


# ── a pass never answers for a point that deadlocks now ─────────────────────────────────

HANG_BRIEF = """# s

## Unit
A two-task dataflow region.

## Landing spot
unknown

## Questions
1. Does the design hang under back-pressure?
"""
HANG_CONTRACT = """# Contract

Status: **approved** (2026-11-29, by the researcher).

## 8. Evidence plan
- Q1: function at `sim_rtl`, metrics `deadlock_free`
"""


def _git(root: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root,
                   check=True, capture_output=True)


def _hang_study(tmp_path: Path) -> Path:
    root = hls_study(tmp_path)
    (root / "brief.md").write_text(HANG_BRIEF)
    (root / "contract.md").write_text(HANG_CONTRACT)
    (root / "hw" / "hls" / "pt.cpp").write_text("void pt() {}\n")
    (root / "tb" / "hls").mkdir(parents=True)
    (root / "tb" / "hls" / "tb_pt.cpp").write_text("int main() { return 0; }\n")
    (root / "model" / "gen_vectors.py").write_text("CASES = ['short']\n")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    return root


def _stall(root: Path, ok: bool, n: int = 4) -> dict:
    rec = results.record(root, link="function", tier="sim_rtl", ok=ok, harness="stall",
                         metrics={"deadlock_free": (ok, "bool"), "runs": (3, "count"),
                                  "stall_p": (0.3, "fraction")},
                         tools={"stall_bench": "6"}, params={"G": n}, role="candidate",
                         unit="pt", note="PASS" if ok else "DEADLOCK; FULL FIFO val_s_U")
    results.append(root, rec)
    return rec


def test_a_vector_or_testbench_change_stales_the_stall_record(tmp_path):
    """The stall check runs on the C testbench's words: a change to the vector writer or
    to the testbench makes its record stale; a change elsewhere does not."""
    root = _hang_study(tmp_path)
    rec = _stall(root, True)
    assert not staleness.Checker(root, [rec]).check(rec).stale
    (root / "model" / "gen_vectors.py").write_text("CASES = ['short', 'n1024']\n")
    _git(root, "commit", "-qam", "the frame the contract names")
    assert staleness.Checker(root, [rec]).check(rec).stale
    rec2 = _stall(root, True)
    (root / "tb" / "hls" / "tb_pt.cpp").write_text("int main() { return 1; }\n")
    _git(root, "commit", "-qam", "testbench")
    assert staleness.Checker(root, [rec2]).check(rec2).stale


def test_the_latest_stall_run_answers_for_its_point_whatever_its_ok(tmp_path):
    """The reviewer's case: a pass, then the vectors gain the frame that deadlocks and the
    same point fails. The plan's answer is the failure, named in the answer line and the
    status, not the earlier pass; the bit-exact table shows the failure marked."""
    root = _hang_study(tmp_path)
    old = _stall(root, True)
    (root / "model" / "gen_vectors.py").write_text("CASES = ['short', 'n1024']\n")
    _git(root, "commit", "-qam", "the frame the contract names")
    bad = _stall(root, False)
    other = _stall(root, True, n=8)
    b = dossier.build(root, lint=False)
    text = dossier.markdown(b.audit)
    q1 = text.split("### Q1.", 1)[1].split("\n### ", 1)[0]
    short = lambda i: i.rsplit("-", 1)[1]  # noqa: E731
    assert "a stall check failed at its latest run" in q1 and short(bad["id"]) in q1
    assert "false at 1" in q1 and short(old["id"]) not in q1 and short(other["id"]) in q1
    brief = dossier.markdown(b.brief)
    row = next(ln for ln in brief.splitlines() if ln.startswith("| Q1"))
    assert "as planned" not in row and "no at 1" in row, row
    assert f"`{short(bad['id'])}` **FAILED**" in text  # in the bit-exact table, marked
    health = text.split("Record health", 2)[-1]
    assert short(bad["id"]) in health  # and still a failed run under record health


def test_a_simulator_absent_skips_the_step_and_writes_no_record(tmp_path, monkeypatch):
    """Verilator absent: the step is SKIPPED, nothing is recorded, the regression passes
    only WITH GAPS, never as a pass of the step."""
    from agentsparse.harness.stall import ports

    def absent(*a, **kw):
        raise FileNotFoundError("verilator not found")

    monkeypatch.setattr(ports, "elaborate", absent)
    root = make(tmp_path, "cn_pair", "[stall]\n")
    out = regress.Run(root, through="stall", only=["stall"], echo=None).run()
    st = out["steps"][-1]
    assert (st["name"], st["status"]) == ("stall", "skip") and "verilator" in st["detail"]
    assert out["ok"] and out["gaps"] == ["stall SKIPPED"]
    recs = root / "results" / "records.jsonl"
    assert not recs.exists() or not recs.read_text().strip()


def test_a_case_that_wrote_no_stall_vectors_fails_the_step(tmp_path):
    root = make(tmp_path, "cn_pair", "[stall]\n")
    vec = root / "build" / "default" / "vectors"
    (vec / "cases.txt").write_text("c1\nc2\n")
    with pytest.raises(StallError, match="no stall vectors for case.s. c2"):
        step.cases(vec, None)
    assert [p.name for p in step.cases(vec, ["c1"])] == ["c1"]


def test_asp_next_points_a_hang_question_without_a_stall_record_to_the_step(tmp_path):
    root = _hang_study(tmp_path)
    rec = results.record(root, link="function", tier="sim_rtl", ok=True,
                         metrics={"bit_exact": (True, "bool")}, tools={"t": "1"},
                         params={"G": 4}, role="candidate", unit="pt")
    results.append(root, rec)
    from agentsparse.guide.advice import _evidence

    state = guide.read(root, lint=False)
    steps = _evidence(state)  # the evidence steps (the test brief is not filled in)
    assert not any("names metric(s) no record" in s.title for s in steps)
    s = next(s for s in steps if "no stall check has run" in s.title)
    assert "[stall]" in s.why and "asp regress --through stall" in s.commands
    assert "no stall check has run for its deadlock_free" in guide.render(state, steps)


def test_the_stall_step_is_a_rung_below_vivado_kept_for_a_no_vivado_brief(tmp_path):
    """`--through stall` runs Verilator on the RTL csynth made (its record at sim_rtl):
    a brief that excludes Vivado keeps it, and an hls study with [stall] has its commands
    kept to sim_rtl, which runs the step, not to csynth; a stop at sim_c or est_hls does
    not reach it."""
    from agentsparse.guide import bounds

    cmd = "asp regress --through stall"
    assert bounds.bound(cmd, None, "hls", no_vivado="no Vivado") == cmd
    assert bounds.bound(cmd, "sim_rtl", "hls") == cmd
    assert bounds.bound(cmd, "sim_c", "hls") == "asp regress --through sim_c"
    assert bounds.bound(cmd, "est_hls", "hls") == "asp regress --through hls"
    assert "--through sim_rtl" in bounds.bound("asp regress", None, "hls",
                                               no_vivado="no Vivado", stall=True)
    assert "--through hls" in bounds.bound("asp regress", None, "hls", no_vivado="no Vivado")
    names = regress.Run(hls_study(tmp_path, "[stall]\n"), through="sim_rtl", record=False,
                        echo=None).planned()
    assert "stall" in names  # the rung kept for such a brief runs the step
