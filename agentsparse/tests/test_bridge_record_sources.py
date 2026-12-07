"""What the bridge producers record of the run they import or record:
``asp results import`` takes the study commit the document names, not the commit the study
is at when the import runs; a scenario that judged nothing has no verdict; a card
scenario names its bitstream; a simulator's numbers never land at the card tier."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.bridge import scenario
from agentsparse.bridge.errors import BridgeError
from agentsparse.bridge.evidence import import_documents
from agentsparse.dossier import staleness


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def study(tmp_path: Path) -> Path:
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\nflavor = "rtl"\n')
    (root / "model" / "config.py").write_text('PARAMS = {"K": 8}\n')
    (root / "model" / "unit.py").write_text("def f(x):\n    return x\n")
    _git(root, "init", "-q")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "eval here")
    return root


def _doc(path: Path, meta: dict) -> Path:
    block = {"link": "accuracy", "tier": "eval", "estimated": False, "ok": True,
             "role": "candidate", "variant": "v", "params": {"k": 8},
             "workload": "m:wikitext:limit=8", "metrics": {"ppl": {"value": 12.0,
                                                                    "unit": "ppl"}},
             "tools": {"torch_model_injector": "0.2"}, "artifacts": [], "note": "n"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"record": block, "_run_meta": {
        "timestamp": "2020-01-01T00:00:00+0000", **meta}}))
    return path


def _model_change(root: Path) -> str:
    (root / "model" / "unit.py").write_text("def f(x):\n    return 2 * x\n")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam",
         "model change after eval")
    return _git(root, "rev-parse", "--short", "HEAD")


def test_import_records_the_commit_the_document_names(study, tmp_path):
    """the evaluation ran at commit A; the model changed at B; the import ran at B."""
    a = _git(study, "rev-parse", "HEAD")
    b = _model_change(study)
    doc = _doc(tmp_path / "out" / "named.json", {"study_commit": a, "study_dirty": False})
    rec = import_documents(study, [doc])[0]["record"]
    assert rec["source"]["commit"] == a and rec["source"]["dirty"] is False
    assert rec["tools"]["imported_at_commit"] == b and rec["tools"]["study_source"] == \
        "document"
    # the staleness code compares from the evaluation's commit (the change is after it)
    chk = staleness.Checker(study, results.load(study))
    assert not chk.check(rec).unknown and "model/unit.py" in chk.changed_files(a)


def test_import_of_a_document_that_names_no_commit_is_unknown(study, tmp_path):
    b = _model_change(study)
    doc = _doc(tmp_path / "out" / "old.json", {})
    rec = import_documents(study, [doc])[0]["record"]
    assert rec["source"]["commit"] is None and rec["source"]["dirty"] is None
    assert rec["tools"]["imported_at_commit"] == b
    assert rec["tools"]["study_source"] == "unknown"
    f = staleness.Checker(study, results.load(study)).check(rec)
    assert f.unknown  # not fresh evidence of commit b


def test_import_reads_a_dirty_suffix(study, tmp_path):
    a = _git(study, "rev-parse", "--short", "HEAD")
    doc = _doc(tmp_path / "out" / "d.json", {"study_commit": a + "+dirty"})
    rec = import_documents(study, [doc])[0]["record"]
    assert rec["source"] == {**rec["source"], "commit": a, "dirty": True}


def test_import_dirty_wins_and_unstated_dirtiness_is_unknown(study, tmp_path):
    """(review mutant R11: a false flag over a ``+dirty`` suffix survived) A suffix and a
    false flag: dirty. A commit with no word on its tree: dirty unknown, never clean."""
    a = _git(study, "rev-parse", "--short", "HEAD")
    both = _doc(tmp_path / "out" / "b.json", {"study_commit": a + "+dirty",
                                              "study_dirty": False})
    rec = import_documents(study, [both])[0]["record"]
    assert rec["source"]["dirty"] is True and "study_dirty" not in rec["tools"]
    bare = _doc(tmp_path / "out" / "c.json", {"study_commit": a})
    rec = import_documents(study, [bare])[0]["record"]
    assert rec["source"]["commit"] == a and rec["source"]["dirty"] is None
    assert rec["tools"]["study_dirty"] == "unknown"


def test_import_refuses_a_simulator_block_at_the_card_tier(study, tmp_path):
    path = tmp_path / "out" / "sim.json"
    path.parent.mkdir(parents=True)
    block = {"link": "function", "tier": "fpga", "metrics": {"bit_exact": True},
             "tools": {"engine_backend": "fastsim"}}
    path.write_text(json.dumps({"record": block}))
    done = import_documents(study, [path])
    assert done[0]["status"] == "refused" and "not a card run" in done[0]["error"]
    assert not (study / "results" / "records.jsonl").exists()


# ── scenarios ───────────────────────────────────────────────────────────────────────────


def _scenario(backend: str = "fastsim", **calls_kw) -> dict:
    call = {"unit": "u", "identity": {"unit": "u"}, "cycles": 10, **calls_kw}
    return {"format": "scenario-run", "version": "1.0", "backend": backend, "mode": "host",
            "name": "s1", "kernel": {"units": ["u"], "studies": {}}, "clk_mhz": 300,
            "initial": {}, "calls": [call], "end": {}, "scenario_sha256": "ab" * 32,
            "memory": "hbm_u280_banks2"}


def test_a_scenario_that_judged_nothing_has_no_verdict():
    """one call without a reference was ``bit_exact: true``, ``ok: true``."""
    rec = scenario.build(None, _scenario())
    m = {k: v["value"] for k, v in rec["metrics"].items()}
    assert "bit_exact" not in m and m["judgments"] == 0 and m["calls_judged"] == 0
    assert rec["ok"] is False and "NO JUDGMENT MADE" in rec["note"]
    judged = scenario.build(None, _scenario(bit_exact=True))
    assert judged["ok"] and judged["metrics"]["bit_exact"]["value"] is True
    wrong = scenario.build(None, _scenario(bit_exact=False))
    assert not wrong["ok"] and wrong["metrics"]["bit_exact"]["value"] is False


def test_a_card_scenario_names_what_ran(tmp_path, monkeypatch):
    """a card scenario carried no identity; read from the document's bitstream when the
    run did not read it, UNVERIFIED when it names none."""
    import hashlib

    from agentsparse.hwtools import xclbin as xb

    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    x = tmp_path / "op_krnl.xclbin"
    x.write_bytes(b"xclbin2\0" + bytes(408) + bytes.fromhex("cd" * 16) + b"k")
    doc = {**_scenario("card", bit_exact=True), "xclbin": str(x)}
    rec = scenario.build(None, doc)
    t = rec["tools"]
    assert rec["tier"] == "fpga" and t["backend"] == "card"
    assert t["xclbin_sha256"] == hashlib.sha256(x.read_bytes()).hexdigest()
    assert t["identity_read"] == "record"
    from agentsparse.results.card_identity import record_verified

    assert record_verified(rec)
    nameless = scenario.build(None, _scenario("card", bit_exact=True))
    assert nameless["tools"]["identity_verified"] == "false"
    assert "IDENTITY UNVERIFIED" in nameless["note"] and not record_verified(nameless)
    # an identity the run read that names a simulator: never a card record
    with pytest.raises(BridgeError, match="not a card run"):
        scenario.build(None, {**doc, "identity": {"backend": "fastsim"}})


def test_only_an_engine_record_takes_the_unit_studys_commit(study, tmp_path):
    """An accuracy (or function) block that carries the engine's identity keys, as the
    injector's carry of an engine-run document puts them on every record, keeps the
    document's commit (here: none, unknown): only a block marked ``engine_run`` is the run
    of the unit and takes ``unit_study_commit`` (``evidence._ran_at``)."""
    a = _git(study, "rev-parse", "--short", "HEAD")
    _model_change(study)
    ident = {"unit_study_commit": a, "unit_study_dirty": "false",
             "unit_matches_bitstream": "true"}
    path = tmp_path / "out" / "eng.json"
    path.parent.mkdir(parents=True)
    acc = {"link": "accuracy", "tier": "eval", "metrics": {"ppl": {"value": 12.0,
                                                                   "unit": "ppl"}},
           "params": {"k": 8}, "tools": dict(ident)}
    eng = {"link": "function", "tier": "sim_rtl", "metrics": {"bit_exact": True},
           "params": {"k": 8, "memory": "hbm_u280_banks2"},
           "tools": {**ident, "engine_run": "1", "backend": "fastsim"}}
    path.write_text(json.dumps({"records": [acc, eng], "_run_meta": {}}))
    done = {d["record"]["link"]: d["record"] for d in import_documents(study, [path])
            if d["status"] == "imported"}
    assert done["accuracy"]["source"]["commit"] is None
    assert done["accuracy"]["tools"]["study_source"] == "unknown"
    assert done["function"]["source"]["commit"] == a
    assert done["function"]["tools"]["study_source"] == "unit study"


def test_a_record_of_unknown_dirtiness_is_counted_not_clean(tmp_path, monkeypatch):
    """``source.dirty`` null (a commit named without its dirtiness) is not read as clean:
    one reader (``dossier.evidence.dirtiness_unknown``) and a health line of its own."""
    from agentsparse import dossier
    from agentsparse.dossier.evidence import dirtiness_unknown, is_dirty

    assert dirtiness_unknown({"source": {"commit": "abc", "dirty": None}})
    assert not dirtiness_unknown({"source": {"commit": "abc", "dirty": False}})
    assert not dirtiness_unknown({"source": {"commit": None, "dirty": None}})  # no commit
    assert not is_dirty({"source": {"commit": "abc", "dirty": None}})
    import re
    import shutil

    fixture = Path(__file__).parent / "fixtures" / "dossier" / "study"
    root = tmp_path / "d"
    shutil.copytree(fixture, root, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.chdir(tmp_path)
    path = root / "results" / "records.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for r in rows:
        r["source"]["dirty"] = None
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    d = dossier.build(root, lint=False)
    brief, audit = dossier.markdown(d.brief), dossier.markdown(d.audit)
    n = int(re.search(r"(\d+) whose dirtiness is unknown", brief).group(1))
    assert n > 0 and f"{n} record(s) shown name their commit but not whether" in audit
    assert "from a modified working tree" not in brief  # not read as dirty either
    clean = dossier.markdown(dossier.build(fixture, lint=False).brief)
    assert "dirtiness is unknown" not in clean


def test_import_of_a_document_in_the_injectors_portable_form(study):
    """What ``tmi eval`` writes in a study since 2026-12-02: the record block names its
    artifacts relative to the study root (the spec, the document itself), the document's
    own fields relative to its directory, and ``_run_meta.study_commit`` /
    ``study_dirty`` from the study's git work tree. The import cites the study's files, keeps
    no injector path in the note, and takes the commit the document names."""
    a = _git(study, "rev-parse", "--short", "HEAD")
    (study / "spec.json").write_text('{"format": 1, "params": {"K": 8}}')
    path = _doc(study / "results" / "eval" / "x.json", {"study_commit": a,
                                                         "study_dirty": False})
    doc = json.loads(path.read_text())
    doc["record"]["artifacts"] = ["spec.json", "results/eval/x.json"]
    doc["injector"] = {"shared_spec": {"path": "../../spec.json"}}
    path.write_text(json.dumps(doc))
    rec = import_documents(study, [path])[0]["record"]
    assert rec["artifacts"] == ["results/eval/x.json", "spec.json"]
    assert "injector artifacts" not in rec["note"]
    assert rec["source"]["commit"] == a and rec["source"]["dirty"] is False
    assert rec["tools"]["study_source"] == "document"


def _another_study(at: Path, name: str = "b") -> Path:
    (at / "model").mkdir(parents=True)
    (at / "study.toml").write_text(f'[study]\nname = "{name}"\ntop = "u"\nflavor = "rtl"\n')
    (at / "model" / "unit.py").write_text("def f(x):\n    return x\n")
    return at


def test_a_commit_of_another_repository_is_not_this_studys(study, tmp_path):
    """Run from this study with another study's spec: the document names the other
    study's commit (``study_commit``). Imported here, its source reads unknown, with a note
    naming why, never another repository's commit as this study's."""
    other = _another_study(tmp_path / "other")
    _git(other, "init", "-q")
    _git(other, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(other, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "b")
    theirs = _git(other, "rev-parse", "--short", "HEAD")
    doc = _doc(tmp_path / "out" / "x.json", {"study_commit": theirs, "study_dirty": False,
                                             "study_path": "."})
    rec = import_documents(study, [doc])[0]["record"]
    assert rec["source"]["commit"] is None and rec["source"]["dirty"] is None
    assert rec["tools"]["study_source"] == "unknown"
    assert "not a commit of this study's repository" in rec["tools"]["study_commit_refused"]
    assert theirs in rec["note"] and "not a commit of this study" in rec["note"]
    f = staleness.Checker(study, results.load(study)).check(rec)
    assert f.unknown


def test_another_study_of_the_same_repository_is_not_this_one(tmp_path):
    """Two studies in one repository: a document naming the other study's directory
    (``study_path``) reads unknown here although its commit is in this repository; before,
    it read checkable, current and clean."""
    top = tmp_path / "mono"
    a = _another_study(top / "a", "a")
    _another_study(top / "b", "b")
    _git(top, "init", "-q")
    _git(top, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(top, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    head = _git(top, "rev-parse", "--short", "HEAD")
    other = _doc(tmp_path / "out" / "b.json", {"study_commit": head, "study_dirty": False,
                                               "study_path": "b"})
    rec = import_documents(a, [other])[0]["record"]
    assert rec["source"]["commit"] is None and rec["tools"]["study_source"] == "unknown"
    assert "study at b" in rec["tools"]["study_commit_refused"]
    own = _doc(tmp_path / "out" / "a.json", {"study_commit": head, "study_dirty": False,
                                             "study_path": "a"})
    rec = import_documents(a, [own])[0]["record"]
    assert rec["source"]["commit"] == head and rec["tools"]["study_source"] == "document"
    assert "study_commit_refused" not in rec["tools"]


# ── the injector's study commit (tmi eval: _run_meta.study_commit / study_dirty) ──────────


def test_the_dirty_rule_the_injector_borrows_sees_a_commit_made_during_the_run(study):
    """``tmi eval`` takes ``study_dirty`` from this package's rule: ``records.source`` as
    the run begins, ``records.during`` as its document is written. A source committed
    during the run is dirty, prose committed during it is not. Runs without the injector
    (the mirror of the injector's test)."""
    from agentsparse.results import records as rec_mod

    start = rec_mod.source(study)
    (study / "model" / "unit.py").write_text("def f(x):\n    return 3 * x\n")
    _git(study, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "source")
    assert rec_mod.during(start, rec_mod.source(study), study)["dirty"] is True
    start = rec_mod.source(study)
    (study / "decisions.md").write_text("prose\n")
    _git(study, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(study, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "prose")
    assert rec_mod.during(start, rec_mod.source(study), study)["dirty"] is False


def test_the_injectors_study_commit_imports_as_written(study, tmp_path, needs_injector):
    """End to end through the injector's own functions (torch-free): a run of this study
    imports with this study's commit and the dirtiness of a source committed during the
    run; a run that took another study's spec (symbolic link included) reads unknown
    here."""
    from torch_model_injector.provenance import study_meta, study_start

    start = study_start(study)
    (study / "model" / "unit.py").write_text("def f(x):\n    return 4 * x\n")
    _git(study, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "during")
    meta = study_meta(start)
    rec = import_documents(study, [_doc(tmp_path / "out" / "own.json", meta)])[0]["record"]
    assert rec["source"] == {**rec["source"], "commit": start["commit"], "dirty": True}
    assert rec["tools"]["study_source"] == "document"

    other = _another_study(tmp_path / "other")
    _git(other, "init", "-q")
    _git(other, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(other, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "b")
    (study / "spec_link").symlink_to(other / "model")  # the spec's real study is other
    meta = study_meta(study_start((study / "spec_link").resolve(), study))
    assert meta["study_commit"] == _git(other, "rev-parse", "--short", "HEAD")
    rec = import_documents(study, [_doc(tmp_path / "out" / "b.json", meta)])[0]["record"]
    assert rec["source"]["commit"] is None and rec["tools"]["study_source"] == "unknown"
