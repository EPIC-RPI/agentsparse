"""``asp results import``: the injector's commit and dirty flag, the document copied into
the study and cited relative to its root, a directory imported idempotently, and a
baseline without params paired on workload (``--pair-on workload``)."""

from __future__ import annotations

import json
from pathlib import Path

from test_bridge_flow import FIX, study  # noqa: F401  (fixture)

from agentsparse import cli, guide, results
from agentsparse.bridge.evidence import import_documents, injector_provenance
from agentsparse.results import records as rec_mod


def _doc(path: Path, *, role: str = "candidate", params: dict | None = None,
         ppl: float = 12.0, meta: dict | None = None, variant: str = "v") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    block = {"link": "accuracy", "tier": "eval", "estimated": False, "ok": True,
             "role": role, "variant": variant, "params": params or {},
             "workload": "m:wikitext:limit=8", "metrics": {"ppl": {"value": ppl,
                                                                    "unit": "ppl"}},
             "tools": {"torch_model_injector": "0.2"},
             "artifacts": [str(path), "docs/results/x/" + path.name], "note": "n"}
    path.write_text(json.dumps({"record": block, "_run_meta": meta or {}}))
    return path


def test_injector_provenance_forms():
    assert injector_provenance({"_run_meta": {"torch_model_injector_commit": "abc1234"}}) \
        == {"injector_commit": "abc1234"}  # no flag in the document: none written
    assert injector_provenance({"_run_meta": {"torch_model_injector_commit": "abc1234+dirty"}}
                               ) == {"injector_commit": "abc1234", "injector_dirty": "true"}
    assert injector_provenance({"_run_meta": {"torch_model_injector_commit": "abc1234",
                                              "torch_model_injector_dirty": False,
                                              "torch_model_injector_commit_at_end": "def5678"}}
                               ) == {"injector_commit": "abc1234", "injector_dirty": "false",
                                     "injector_commit_at_end": "def5678"}
    assert injector_provenance({}) == {}


def test_import_copies_the_document_and_carries_the_injector_commit(study, tmp_path):  # noqa: F811
    doc = _doc(tmp_path / "out" / "a.json", params={"k": 8},
               meta={"torch_model_injector_commit": "abc1234+dirty"})
    done = import_documents(study, [doc])
    rec = done[0]["record"]
    assert done[0]["status"] == "imported"
    # the document names no study commit: unknown, never the study's commit at the import
    # (it once was the import commit) nor the injector's
    assert rec["source"]["commit"] is None and rec["tools"]["study_source"] == "unknown"
    assert rec["tools"]["injector_commit"] == "abc1234"
    assert rec["tools"]["injector_dirty"] == "true"
    cited = [a for a in rec["artifacts"]]
    assert len(cited) == 1 and cited[0].startswith("results/imported/a-")
    assert (study / cited[0]).read_bytes() == doc.read_bytes()
    assert not any(a.startswith("/") for a in rec["artifacts"])
    # the source as a record writes a path (results.md, "Host paths")
    assert "imported from " + rec_mod.neutral_text(str(doc.resolve()), study) in rec["note"]
    # asp next counts a record of a dirty injector tree with the dirty records
    assert any(r["id"] == rec["id"] for r in guide.read(study, lint=False).dirty)


def test_import_dir_is_idempotent_and_skips_files_without_a_block(study, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "sweep"
    _doc(out / "a.json", params={"k": 8})
    _doc(out / "sub" / "b.json", params={"k": 16}, ppl=13.0)
    (out / "specs").mkdir()
    (out / "specs" / "spec_a.json").write_text(json.dumps({"policy": "x"}))
    assert cli.main(["-C", str(study), "results", "import", str(out)]) == 0
    text = capsys.readouterr().out
    assert "appended 2 record(s)" in text and "1 file(s) without a record block skipped" in text
    assert cli.main(["-C", str(study), "results", "import", str(out)]) == 0
    assert "appended 0 record(s)" in capsys.readouterr().out
    assert len(results.load(study)) == 2


def test_records_imported_before_the_copy_are_recognised(study, tmp_path):  # noqa: F811
    # a record of the earlier importer: the document's absolute path as its artifact
    doc = _doc(tmp_path / "old" / "a.json", params={"k": 8})
    rec = import_documents(study, [doc], dry_run=True)[0]["record"]
    rec["artifacts"] = [str(doc.resolve())]
    rec["tools"].pop("document_sha256")
    results.append(study, rec)
    again = import_documents(study, [doc])
    assert [d["status"] for d in again] == ["duplicate"]


def test_pair_on_workload_records_the_baseline_per_candidate_point(study, tmp_path):  # noqa: F811
    out = tmp_path / "sweep"
    _doc(out / "base.json", role="baseline", variant="dense", ppl=10.0)
    _doc(out / "a.json", params={"k": 8}, ppl=12.0)
    _doc(out / "b.json", params={"k": 16}, ppl=11.0)
    done = import_documents(study, [out], pair_on="workload")
    assert sum(d["status"] == "imported" for d in done) == 4
    rows = results.load(study)
    bases = [r for r in rows if r["role"] == "baseline"]
    assert sorted(r["params"]["K"] for r in bases) == [8, 16]
    pairs = results.vs_baseline(rows, "ppl")
    assert sorted((p["params"]["K"], p["ratio"]) for p in pairs) == [(8, 1.2), (16, 1.1)]
    # one copy of the baseline document, cited by both baseline records
    assert len({r["artifacts"][0] for r in bases}) == 1
    again = import_documents(study, [out], pair_on="workload")
    assert all(d["status"] == "duplicate" for d in again)


def test_without_pair_on_the_baseline_keeps_its_empty_params(study, tmp_path):  # noqa: F811
    done = import_documents(study, [FIX / "eval_baseline.json"])
    assert done[0]["record"]["params"] == {}
