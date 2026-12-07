"""Paths in written documents (docpaths): relative to the document or its study where a
reader can resolve them, absolute only where nothing else means anything. Before
2026-12-02 every capture manifest and result document named absolute machine paths
(the spec, the document itself), which a study then committed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from torch_model_injector.capture import write_captures
from torch_model_injector.eval.evaluator import record_fields, reference_block
from torch_model_injector.sharedspec import load_shared_spec

SPEC = {"format": 1, "params": {"K": 4},
        "quant": {"law": "vllm", "input": {"dtype": "int8", "scale": "per_row_absmax"},
                  "weight": {"dtype": "int8", "scale": "per_row_absmax"}}}


def _study(at: Path) -> Path:
    at.mkdir(parents=True)
    (at / "study.toml").write_text('[study]\nname = "s"\n')
    (at / "spec.json").write_text(json.dumps(SPEC))
    return at


def _arrays() -> dict:
    x = np.zeros((2, 4), np.float32)
    return {"m.down_proj": {"input": x, "weight": np.zeros((3, 4), np.float32),
                            "output": np.zeros((2, 3), np.float32)}}


def test_capture_manifest_names_its_spec_beside_it(tmp_path) -> None:
    root = _study(tmp_path / "study")
    spec = load_shared_spec(root / "spec.json")
    (root / "texts.txt").write_text("a b c\n")
    out = root / "build" / "captures"
    write_captures(out, _arrays(), {}, model_id="m", revision=None,
                   source={"text_file": str((root / "texts.txt").resolve()), "limit": 1},
                   shared=spec)
    m = json.loads((out / "m.down_proj.capture.json").read_text())
    assert m["spec"]["path"] == "../../spec.json"
    assert m["source"]["text_file"] == "../../texts.txt"
    assert (out / m["spec"]["path"]).resolve() == (root / "spec.json").resolve()

    # outside any study or work tree: nothing shared by writer and reader, kept absolute
    loose = tmp_path / "loose"
    write_captures(loose, _arrays(), {}, model_id="m", revision=None, source={},
                   shared=spec)
    m = json.loads((loose / "m.down_proj.capture.json").read_text())
    assert m["spec"]["path"] == str((root / "spec.json").resolve())


def _eval_doc(spec_path: Path, ref_path: Path) -> dict:
    shared = load_shared_spec(spec_path)
    ref = load_shared_spec(ref_path)
    return {"label": "x", "results": {"wikitext": {"word_perplexity,none": 10.0}},
            "injector": {"spec": None, "injected_targets": ["t"], "summary": {},
                         "per_target": {},
                         "shared_spec": {"path": shared.path, "sha256": shared.sha256,
                                         "content": shared.raw, "params_taken": {},
                                         "fixed_point": True, "numerics": shared.describe(),
                                         "law": shared.law, "targets": ["t"],
                                         "cell_targets": [], "per_target": {},
                                         "stream_stats": None},
                         "reference_spec": reference_block(ref)},
            "_run_meta": {"model": "m", "tasks": ["wikitext"], "limit": 1,
                          "max_length": 64}}


def test_result_document_paths_in_a_study(tmp_path) -> None:
    from torch_model_injector.docpaths import portable_document, resolve

    root = _study(tmp_path / "study")
    (root / "ref.json").write_text(json.dumps(SPEC))
    out = root / "results" / "eval" / "x.json"
    doc = _eval_doc(root / "spec.json", root / "ref.json")
    doc["record"] = record_fields(doc, out)
    assert str(out.resolve()) in doc["record"]["artifacts"]  # before: absolute
    portable_document(doc, out.parent)
    shared = doc["injector"]["shared_spec"]
    assert shared["path"] == "../../spec.json"  # beside the document
    assert doc["injector"]["reference_spec"]["path"] == "../../ref.json"
    assert resolve(shared["path"], out.parent).resolve() == (root / "spec.json").resolve()
    # the record block: relative to the study root, as the importer reads artifacts
    assert doc["record"]["artifacts"] == ["spec.json", "results/eval/x.json"]
    assert "reference spec ref.json" in doc["record"]["note"]
    assert str(tmp_path) not in json.dumps(doc)

    # a spec in another tree stays absolute: nothing else names it
    other = _study(tmp_path / "other")
    doc = _eval_doc(other / "spec.json", root / "ref.json")
    doc["record"] = record_fields(doc, out)
    portable_document(doc, out.parent)
    assert doc["injector"]["shared_spec"]["path"] == str((other / "spec.json").resolve())
    assert doc["record"]["artifacts"] == [str((other / "spec.json").resolve()),
                                          "results/eval/x.json"]


def test_old_documents_load_and_keep_their_absolute_paths(tmp_path) -> None:
    from torch_model_injector.docpaths import portable_document, resolve

    root = _study(tmp_path / "study")
    doc = _eval_doc(root / "spec.json", root / "spec.json")
    old = json.loads(json.dumps(doc))
    assert resolve(old["injector"]["shared_spec"]["path"], tmp_path / "anywhere") == \
        (root / "spec.json").resolve()
    # outside any study or work tree, a document is written as before
    out = tmp_path / "runs" / "x.json"
    doc["record"] = record_fields(doc, out)
    before = json.loads(json.dumps(doc))
    assert portable_document(doc, out.parent) == before
    # a document already in the new form is left as it is
    new = _eval_doc(root / "spec.json", root / "spec.json")
    new["record"] = record_fields(new, root / "r" / "x.json")
    portable_document(new, root / "r")
    again = json.loads(json.dumps(new))
    assert portable_document(new, root / "r") == again


# ------------------------------------------------- a run (lm-eval stubbed, CPU, no model)
class _FakeLM:
    def __init__(self) -> None:
        from types import SimpleNamespace

        from torch import nn

        self.model = nn.Module()
        self.model.lin = nn.Linear(2, 2)
        self.model.config = SimpleNamespace(_attn_implementation="eager")
        self.max_length = 64
        self.max_gen_toks = 8


def _git(root: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                           *args], check=True, capture_output=True, text=True).stdout.strip()


def _fake_run(monkeypatch, out: Path, spec: Path | None, shared: Path | None = None):
    import pytest

    lm_eval = pytest.importorskip("lm_eval")
    from torch_model_injector.eval import evaluator as ev_mod

    monkeypatch.setattr(lm_eval, "simple_evaluate", lambda **kw: {
        "results": {"wikitext": {"word_perplexity,none": 10.0}}, "versions": {},
        "n-samples": {}})
    monkeypatch.setattr(ev_mod, "check_tasks", lambda names, md=None, ip=None: {})
    monkeypatch.setattr(ev_mod, "task_manager", lambda md=None, ip=None: "tm")
    ev = ev_mod.Evaluator("fake-model", device="cpu", dtype="float32")
    ev._lm = _FakeLM()
    if shared is not None:  # a policy run: it takes the shared spec
        doc = ev.run(["wikitext"], {"policy": "identity", "include": ["*lin"]},
                     output_path=out, shared=load_shared_spec(shared))
    else:
        ref = None if spec is None else load_shared_spec(spec)  # the baseline: no shared
        doc = ev.run(["wikitext"], None, output_path=out, reference=ref)
    return json.loads(out.read_text()) if out.is_file() else doc


def test_a_run_in_a_study_names_paths_relative_and_its_study_commit(tmp_path,
                                                                    monkeypatch) -> None:
    """``tmi eval`` from a study: the document names the spec and itself relative (fields
    beside the document, the record block from the study root) and the study commit the
    run began from, with its dirtiness by the framework's rule when agentsparse is
    importable (``_run_meta.study_commit`` / ``study_dirty``, read by ``asp results
    import``). Before: absolute paths and no study commit."""
    import importlib.util

    root = tmp_path / "study"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\n')
    (root / "spec.json").write_text(json.dumps({"format": 1, "params": {"K": 4}}))
    (root / "model" / "config.py").write_text("PARAMS = {'K': 4}\n")
    (root / "decisions.md").write_text("d\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    head = _git(root, "rev-parse", "--short", "HEAD")
    monkeypatch.chdir(root)
    framework = importlib.util.find_spec("agentsparse") is not None

    doc = _fake_run(monkeypatch, root / "results" / "eval" / "b.json", root / "spec.json")
    assert doc["injector"]["reference_spec"]["path"] == "../../spec.json"
    assert doc["record"]["artifacts"] == ["results/eval/b.json"]
    assert "reference spec spec.json" in doc["record"]["note"]
    assert str(tmp_path) not in json.dumps(doc)
    meta = doc["_run_meta"]
    assert meta["study_commit"] == head
    if framework:
        assert meta["study_dirty"] is False  # the run's own output (results/) is no source
        (root / "decisions.md").write_text("prose edited\n")
        meta = _fake_run(monkeypatch, root / "results" / "eval" / "c.json",
                         root / "spec.json")["_run_meta"]
        assert meta["study_dirty"] is False
        (root / "model" / "config.py").write_text("PARAMS = {'K': 5}\n")  # a source
        meta = _fake_run(monkeypatch, root / "results" / "eval" / "d.json",
                         root / "spec.json")["_run_meta"]
        assert meta["study_commit"] == head and meta["study_dirty"] is True
    else:  # the dirty rule is the framework's: unknown without it
        assert "study_dirty" not in meta

    # outside a study: no study commit, absolute paths (no base a reader shares)
    loose = tmp_path / "loose"
    loose.mkdir()
    monkeypatch.chdir(loose)
    doc = _fake_run(monkeypatch, loose / "x.json", None)
    assert "study_commit" not in doc["_run_meta"]
    assert doc["record"]["artifacts"] == [str((loose / "x.json").resolve())]


def _study_repo(at: Path, name: str) -> Path:
    (at / "model").mkdir(parents=True)
    (at / "study.toml").write_text(f'[study]\nname = "{name}"\n')
    (at / "spec.json").write_text(json.dumps({"format": 1, "params": {"K": 4}}))
    (at / "model" / "config.py").write_text("PARAMS = {'K': 4}\n")
    (at / "decisions.md").write_text("d\n")
    _git(at, "init", "-q")
    _git(at, "add", "-A")
    _git(at, "commit", "-qm", "c")
    return at


def _framework() -> bool:
    import importlib.util

    return importlib.util.find_spec("agentsparse") is not None


def test_the_shared_specs_study_is_chosen_before_the_working_directorys(tmp_path,
                                                                        monkeypatch) -> None:
    """Run from study A with study B's spec: the document names B's commit (the study the
    spec, and so the numbers, came from), also when A reaches B's spec through a symbolic
    link; ``study_path`` names B's directory inside its repository (``.``). The import into
    A then refuses to call it A's (the framework's evidence tests)."""
    a = _study_repo(tmp_path / "a", "a")
    b = _study_repo(tmp_path / "b", "b")
    (a / "b_spec.json").symlink_to(b / "spec.json")
    monkeypatch.chdir(a)
    head_b = _git(b, "rev-parse", "--short", "HEAD")
    for spec in (b / "spec.json", a / "b_spec.json"):
        doc = _fake_run(monkeypatch, a / "results" / "eval" / f"{spec.stem}.json", None,
                        shared=spec)
        meta = doc["_run_meta"]
        assert meta["study_commit"] == head_b and meta["study_path"] == ".", spec
    # the baseline takes no shared spec: the working directory's study
    meta = _fake_run(monkeypatch, a / "results" / "eval" / "base.json", None)["_run_meta"]
    assert meta["study_commit"] == _git(a, "rev-parse", "--short", "HEAD")


@pytest.mark.skipif(not _framework(), reason="needs agentsparse importable (PYTHONPATH): "
                    "the dirty rule is the framework's")
def test_study_dirty_follows_the_framework_rule_across_the_run(tmp_path) -> None:
    """``study_meta`` reads the study again as the document is written: a source committed
    during the run reads dirty, prose committed during the run does not, a source edited
    and left uncommitted does."""
    from torch_model_injector.provenance import study_meta, study_start

    root = _study_repo(tmp_path / "s", "s")
    start = study_start(root)
    assert start["dirty"] is False
    (root / "model" / "config.py").write_text("PARAMS = {'K': 5}\n")
    _git(root, "commit", "-qam", "a source, during the run")
    meta = study_meta(start)
    assert meta["study_commit"] == start["commit"] and meta["study_dirty"] is True

    start = study_start(root)
    (root / "decisions.md").write_text("prose, during the run\n")
    _git(root, "commit", "-qam", "prose")
    assert study_meta(start)["study_dirty"] is False

    start = study_start(root)
    (root / "model" / "config.py").write_text("PARAMS = {'K': 6}\n")  # left uncommitted
    assert study_meta(start)["study_dirty"] is True


def test_a_study_git_does_not_track_takes_no_commit(tmp_path) -> None:
    """A study in an ignored (or untracked) directory of a larger repository: that
    repository's commit is not the study's, so no study fields."""
    from torch_model_injector.provenance import study_meta, study_start

    big = tmp_path / "big"
    big.mkdir()
    (big / ".gitignore").write_text("scratch/\n")
    _git(big, "init", "-q")
    _git(big, "add", "-A")
    _git(big, "commit", "-qm", "c")
    for sub in ("scratch", "loose"):  # ignored, then untracked
        st = big / sub / "s"
        (st / "model").mkdir(parents=True)
        (st / "study.toml").write_text('[study]\nname = "s"\n')
        assert study_start(st) is None, sub
        assert study_meta(study_start(st)) == {}


def test_a_study_inside_a_larger_repository_names_its_directory(tmp_path) -> None:
    from torch_model_injector.provenance import study_start

    big = tmp_path / "big"
    st = big / "studies" / "s"
    (st / "model").mkdir(parents=True)
    (st / "study.toml").write_text('[study]\nname = "s"\n')
    _git(big, "init", "-q")
    _git(big, "add", "-A")
    _git(big, "commit", "-qm", "c")
    assert study_start(st)["path"] == "studies/s"


def test_a_document_written_to_the_fallback_names_paths_from_where_it_landed(
        tmp_path, monkeypatch) -> None:
    """When the output directory cannot be written, the document goes to the working
    directory; its relative names are computed from there, never from the directory it
    failed to write."""
    import os

    from torch_model_injector.docpaths import resolve

    root = _study_repo(tmp_path / "s", "s")
    locked = root / "results" / "eval"
    locked.mkdir(parents=True)
    os.chmod(locked, 0o555)
    w = root / "w"
    w.mkdir()
    monkeypatch.chdir(w)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("cannot make a directory read-only here (root?)")
        _fake_run(monkeypatch, locked / "b.json", root / "spec.json")
    finally:
        os.chmod(locked, 0o755)
    landed = sorted(w.glob("*.json"))
    assert len(landed) == 1
    doc = json.loads(landed[0].read_text())
    ref = doc["injector"]["reference_spec"]["path"]
    assert resolve(ref, w).resolve() == (root / "spec.json").resolve()
    assert doc["record"]["artifacts"] == [f"w/{landed[0].name}"]


def test_the_other_fields_and_a_git_work_tree_outside_studies(tmp_path) -> None:
    """``policy_paths``, ``stream_stats`` and ``backend_artifact`` are named beside the
    document; in a git work tree outside any study the fields are
    relative and the record block stays absolute."""
    from torch_model_injector.docpaths import portable_document

    for kind in ("study", "git"):
        top = tmp_path / kind
        out = top / "runs"
        out.mkdir(parents=True)
        if kind == "study":
            (top / "study.toml").write_text('[study]\nname = "s"\n')
        else:
            _git(top, "init", "-q")
        spec = top / "spec.json"
        spec.write_text("{}")
        doc = {"injector": {"shared_spec": {
                   "path": str(spec), "stream_stats": str(out / "x.stream.json"),
                   "backend_artifact": str(out / "x.backend.json")}},
               "_run_meta": {"policy_paths": [{"path": str(top / "plugins")}]},
               "record": {"artifacts": [str(spec), str(out / "x.json")], "note": "n"}}
        portable_document(doc, out)
        shared = doc["injector"]["shared_spec"]
        assert shared["path"] == "../spec.json", kind
        assert shared["stream_stats"] == "x.stream.json", kind
        assert shared["backend_artifact"] == "x.backend.json", kind
        assert doc["_run_meta"]["policy_paths"][0]["path"] == "../plugins", kind
        if kind == "study":
            assert doc["record"]["artifacts"] == ["spec.json", "runs/x.json"]
        else:
            assert doc["record"]["artifacts"] == [str(spec.resolve()),
                                                  str((out / "x.json").resolve())]
