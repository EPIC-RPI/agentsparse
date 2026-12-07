"""``asp next`` reads a record's health by the dossier's rules:
the one rule for "did this record pass" (``results.query.passed``, ``formal_verdict``), and
the shared staleness checker's semantics: a record of HEAD is checked too, one without a
commit is unknown, a record stale only because a checker file changed is its own kind. Its
stale, unknown and failed counts are then the ones ``asp dossier`` gives for the same
study (the expected values below come from the dossier's own builder)."""

from __future__ import annotations

from pathlib import Path

from test_guide import SIM_OK, SV, _git, add, make_study

from agentsparse import guide, results

PACKAGE_FILE = "harness/lib/rtl/asp_fifo.sv"  # package HDL a run used
CHECKER_FILE = "harness/lib/fv/asp_fifo_props.sv"  # a property file it bound


def _commit(root: Path, msg: str) -> None:
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", msg)


def _put(root: Path, rec: dict) -> dict:
    results.append(root, rec)
    return rec


def _with(root: Path, link: str, tier: str, metrics: dict, n: int, **source) -> dict:
    rec = results.record(root, link=link, tier=tier, metrics=metrics, tools={"t": "1"},
                         params={"W": 8, "N": n}, role="candidate", ok=True,
                         estimated=tier == "model", unit="tiny_top")
    rec["source"].update(source)
    return _put(root, rec)


def _health_study(tmp_path: Path) -> tuple[Path, dict[str, dict]]:
    root = make_study(tmp_path)
    recs = {"sim_old": add(root, "function", "sim_rtl", SIM_OK)}
    # a failed candidate, the latest of its point: once cited, a negative result the
    # dossier shows in its place (and checks for staleness)
    recs["neg"] = add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (-0.5, "ns")},
                      ok=False, params={"W": 8, "N": 7})
    # the design changes: the simulation above no longer describes it
    (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV.replace("a + b", "a - b"))
    _commit(root, "change")
    # recorded at HEAD: stale all the same, the package HDL the run used has changed
    recs["head_pkg"] = _with(root, "function", "sim_rtl", SIM_OK, 3,
                             package_sources={PACKAGE_FILE: "00000000"})
    # recorded at HEAD, only a property file it bound changed: checker changed
    recs["head_chk"] = _with(root, "function", "sim_rtl", SIM_OK, 5,
                             package_sources={CHECKER_FILE: "00000000"})
    # no commit: whether it describes the source cannot be told
    recs["no_commit"] = _with(root, "function", "model",
                              {"tests": (3, "count"), "passed": (3, "count")}, 6, commit=None)
    # stamped ok: true, but it missed timing: failed by the one rule
    recs["wns"] = add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (-0.2, "ns")})
    # an earlier failed run of a point that a later run replaced
    recs["old_fail"] = add(root, "cost", "synth_fpga", {"lut": (9, "count")}, ok=False,
                           params={"W": 8, "N": 2})
    recs["new_pass"] = add(root, "cost", "synth_fpga", {"lut": (9, "count"),
                                                         "wns_ns": (0.3, "ns")},
                           params={"W": 8, "N": 2})
    return root, recs


def _dossier(root: Path, monkeypatch):
    """The dossier's builder after a full build (its record-health sets are filled)."""
    import agentsparse.dossier as dossier

    seen = {}

    class Spy(dossier.Builder):  # type: ignore[misc, valid-type]
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["b"] = self

    monkeypatch.setattr(dossier, "Builder", Spy)
    dossier.build(root, lint=False)
    return seen["b"]


def test_asp_next_reads_a_pass_by_the_one_rule(tmp_path):
    root, recs = _health_study(tmp_path)
    state = guide.read(root, lint=False)
    # the timing miss stamped ok: true is a failed latest run, and no cost rung
    assert {r["id"] for r in state.failed} == {recs["wns"]["id"], recs["neg"]["id"]}
    assert {r["id"] for r in state.failed_runs} == {recs["wns"]["id"], recs["old_fail"]["id"],
                                                     recs["neg"]["id"]}
    failed = next(s for s in guide.steps(state) if "failed" in s.title)
    assert recs["wns"]["id"].rsplit("-", 1)[1] in failed.why or recs["wns"]["id"] in failed.why


def test_asp_next_checks_records_of_head_and_says_unknown_and_checker(tmp_path):
    root, recs = _health_study(tmp_path)
    state = guide.read(root, lint=False)
    stale = {r["id"] for r, _ in state.stale}
    assert stale == {recs["sim_old"]["id"], recs["head_pkg"]["id"]}  # neg is not cited here
    assert [r["id"] for r, _ in state.stale_checker] == [recs["head_chk"]["id"]]
    assert "property or checker file changed" in state.stale_checker[0][1]
    assert [r["id"] for r in state.unknown] == [recs["no_commit"]["id"]]
    assert state.n_stale == 3
    titles = [s.title for s in guide.steps(state)]
    assert any(t.startswith("Re-run 2 stale record(s)") for t in titles), titles
    assert any(t.startswith("Re-check 1 record(s) whose checker changed") for t in titles)
    assert "1 record(s) whose commit cannot be checked" in titles


def test_asp_next_counts_agree_with_the_dossier(tmp_path, monkeypatch):
    root, recs = _health_study(tmp_path)
    short, neg = (recs[k]["id"].rsplit("-", 1)[1] for k in ("old_fail", "neg"))
    (root / "decisions.md").write_text(f"# Decisions\n\n## 2026-11-24: slow points\n"
                                       f"`{short}` and `{neg}` missed timing.\n")
    state = guide.read(root, lint=False)
    b = _dossier(root, monkeypatch)
    stale = {r["id"] for r, _ in state.stale} | {r["id"] for r, _ in state.stale_checker}
    assert recs["neg"]["id"] in b.stale_ids  # the negative result shown, made before
    assert stale == b.stale_ids and state.n_stale == len(b.stale_ids) == 4
    assert {r["id"] for r in state.unknown} == b.unknown_ids == {recs["no_commit"]["id"]}
    assert len(state.failed_runs) == len(b.failed_runs()) + len(b.negative) == 3
    assert {r["id"] for r in state.negative} == b.negative == {recs["old_fail"]["id"],
                                                               recs["neg"]["id"]}
    from agentsparse.dossier import staleness

    checker = {i for i, c in b.stale_causes.items() if c == staleness.CAUSE_CHECKER}
    assert checker == {r["id"] for r, _ in state.stale_checker}
    text = guide.render(state, guide.steps(state))
    assert ("3 failed run(s) (2 cited as negative results), 4 stale (1 only because a "
            "checker file changed), 1 whose commit cannot be checked") in text


def test_counts_agree_with_two_bitstreams_of_one_point(tmp_path, monkeypatch):
    """Two runs on two bitstreams whose dense baselines are one point (bridge.md: the
    baseline takes the study's label) while their candidates are two (two variants): the
    dossier pairs each candidate with the baseline of its own bitstream (query.ran_on), so
    it shows the older bitstream's baseline, which is not the latest of its point; asp next
    checks that one too, and both count the same records stale once the design moves on."""
    import json

    from test_engine_records import _bitstream, _clone, _doc
    from test_engine_records import _git as egit
    from test_engine_records import _study as engine_study

    from agentsparse.bridge.evidence import import_documents

    monkeypatch.delenv("ASP_OP_XCLBIN", raising=False)
    study = engine_study(tmp_path / "study")
    unit = _clone(study, tmp_path / "unit_clone")
    docs = []
    for name in ("opspa_a", "opspa_b"):
        xclbin = _bitstream(tmp_path / name, unit)
        xclbin.write_bytes(name.encode())
        eng = {"backend": "card", "check": "policy", "dense_layers": [16],
               "options": {"xclbin": str(xclbin)}, "unit": f"{unit}::op_spa"}
        path = _doc(tmp_path / "out" / f"{name}.json", eng, new=True)
        doc = json.loads(path.read_text())
        doc["record"]["variant"] = f"spa-{name}"
        path.write_text(json.dumps(doc))
        docs.append(path)
    done = import_documents(study, docs)
    assert [d["status"] for d in done] == ["imported"] * 8
    (study / "hw" / "rtl" / "spa_top.sv").write_text("module spa_top; logic b; endmodule\n")
    egit(study, "commit", "-qam", "the design moved on")
    state = guide.read(study, lint=False)
    b = _dossier(study, monkeypatch)
    stale = {r["id"] for r, _ in state.stale} | {r["id"] for r, _ in state.stale_checker}
    older = next(d["record"]["id"] for d in done if d["record"]["role"] == "baseline")
    assert older not in {r["id"] for r in state.latest}  # not the latest of its point
    assert older in b.stale_ids  # shown beside its own bitstream's run, and stale
    assert stale == b.stale_ids and state.n_stale == len(b.stale_ids)


def _agree(root: Path, monkeypatch) -> tuple[set[str], object]:
    state = guide.read(root, lint=False)
    b = _dossier(root, monkeypatch)
    got = ({r["id"] for r, _ in state.stale} | {r["id"] for r, _ in state.stale_checker}
           | {r["id"] for r, _, _ in state.cites_superseded})
    assert got == b.stale_ids, (got - b.stale_ids, b.stale_ids - got)
    assert {r["id"] for r in state.unknown} == b.unknown_ids
    return got, state


def test_call_path_and_unverified_card_runs_are_read_as_the_dossier_shows_them(
        tmp_path, monkeypatch):
    """Sequencer program runs and scenario runs have tables of their
    own in the dossier, which checks them; a card run whose identity is unverified is in
    no table. Made before a design change, the first two read stale in both, the last in
    neither."""
    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)
    prog = add(root, "behaviour", "sim_rtl", {"calls": (3, "count"),
                                               "program_cycles": (100, "cycles")},
               tools={"program_run": "1", "program_sha256": "ab" * 32})
    scen = add(root, "behaviour", "sim_rtl", {"cycles_per_step_mean": (3.0, "cycles")},
               tools={"scenario_run": "1", "scenario_sha256": "cd" * 32},
               params={"W": 8, "N": 3})
    card = add(root, "function", "fpga", {"bit_exact": (True, "bool")},
               tools={"identity_verified": "false", "identity_unverified": "no sha256"})
    (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV.replace("a + b", "a - b"))
    _commit(root, "change")
    stale, _ = _agree(root, monkeypatch)
    assert {prog["id"], scen["id"]} <= stale and card["id"] not in stale


def test_a_declared_table_shows_a_clean_record_before_a_later_dirty_one(tmp_path,
                                                                        monkeypatch):
    """A declared table ([[dossier.tables]]) takes the clean record of a point before a
    later one from a modified tree; the dossier checks both (the later one in its tier
    table), and so does asp next."""
    root = make_study(tmp_path)
    with (root / "study.toml").open("a") as f:
        f.write('\n[[dossier.tables]]\ntitle = "LUT per N"\nlink = "cost"\n'
                'metrics = ["lut"]\nrows = ["N"]\n')
    _commit(root, "a declared table")
    add(root, "function", "sim_rtl", SIM_OK)
    lut = {"lut": (9, "count"), "wns_ns": (0.2, "ns")}
    clean = add(root, "cost", "synth_fpga", lut, params={"W": 8, "N": 9})
    dirty = results.record(root, link="cost", tier="synth_fpga", metrics=lut,
                           tools={"t": "1"}, params={"W": 8, "N": 9}, role="candidate",
                           ok=True, estimated=False, unit="tiny_top")
    dirty["source"]["dirty"] = True
    from datetime import datetime, timedelta

    dirty["ts"] = (datetime.fromisoformat(clean["ts"]) + timedelta(seconds=1)).isoformat()
    _put(root, dirty)
    (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV.replace("a + b", "a - b"))
    _commit(root, "change")
    stale, state = _agree(root, monkeypatch)
    assert clean["id"] not in {r["id"] for r in state.latest}  # the dirty one is latest
    assert {clean["id"], dirty["id"]} <= stale


def test_earlier_failed_runs_not_cited_have_a_step_of_their_own(tmp_path):
    """A failed run a later run of its point replaced is counted by the dossier's record
    health until it is cited or retracted: asp next says so even when no latest run
    failed."""
    root = make_study(tmp_path)
    old = add(root, "cost", "synth_fpga", {"lut": (9, "count")}, ok=False)
    add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (0.3, "ns")})
    state = guide.read(root, lint=False)
    assert not state.failed and [r["id"] for r in state.failed_runs] == [old["id"]]
    step = next(s for s in guide.steps(state) if "earlier failed" in s.title)
    assert step.title == "1 earlier failed run(s) are not cited"
    assert old["id"].rsplit("-", 1)[1] in step.why or old["id"] in step.why
