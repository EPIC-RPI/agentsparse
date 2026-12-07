"""Staleness reads the spec an injector result document ran from where the document names
it (``bridge.docpaths``): since 2026-12-02 ``injector.shared_spec.path`` is relative to the
DOCUMENT's directory, absolute before; a copy under ``results/imported/`` resolves no
relative name. Before the fix a relative name was read against the study root: a point
directory with its own spec read falsely stale, and a document naming ``../../spec.json``
whose spec changed its law read falsely current."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.bridge.docpaths import is_imported_copy, named_path
from agentsparse.dossier.staleness import Checker

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")

Q = {"input": {"dtype": "int8", "scale": "per_row_absmax"},
     "weight": {"dtype": "int8", "scale": "per_row_absmax"}}


def _spec(law: str) -> str:
    return json.dumps({"format": 1, "params": {}, "quant": {**Q, "law": law}})


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                           *args], check=True, capture_output=True, text=True).stdout.strip()


def _doc(path: str, law: str = "vllm") -> str:
    return json.dumps({"injector": {"shared_spec": {
        "path": path, "law": law, "fixed_point": True,
        "content": {"format": 1, "params": {}, "quant": {**Q, "law": law}}}}})


def _check(root: Path, commit: str, art: str):
    rec = {"id": "r-" + art, "link": "accuracy", "tier": "eval",
           "ts": "2026-12-02T10:00:00-05:00", "source": {"commit": commit, "dirty": False},
           "artifacts": [art], "params": {}}
    return Checker(root, [rec]).check(rec)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "study"
    r.mkdir()
    (r / "study.toml").write_text('[study]\nname = "s"\n')
    return r


def test_a_point_directory_with_its_own_spec_is_current(root):
    (root / "spec.json").write_text(_spec("div"))  # the study's spec
    pt = root / "results" / "points" / "p1"
    pt.mkdir(parents=True)
    (pt / "spec.json").write_text(_spec("vllm"))  # the point's spec: what ran
    (pt / "new.json").write_text(_doc("spec.json"))
    (pt / "old.json").write_text(_doc(str((pt / "spec.json").resolve())))
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    c = _git(root, "rev-parse", "--short", "HEAD")
    for name in ("new.json", "old.json"):
        f = _check(root, c, f"results/points/p1/{name}")
        assert not f.stale and f.real == [], name


def test_a_spec_named_from_the_document_that_changed_its_law_is_stale(root):
    ev = root / "results" / "eval"
    ev.mkdir(parents=True)
    (root / "spec.json").write_text(_spec("vllm"))
    (ev / "new.json").write_text(_doc("../../spec.json"))
    (ev / "old.json").write_text(_doc(str((root / "spec.json").resolve())))
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    c = _git(root, "rev-parse", "--short", "HEAD")
    (root / "spec.json").write_text(_spec("div"))
    _git(root, "commit", "-qam", "law now div")
    for name in ("new.json", "old.json"):
        f = _check(root, c, f"results/eval/{name}")
        assert f.stale and "now means 'div'" in str(f.real), name
        assert "its spec spec.json" in str(f.real), name


def test_an_imported_copy_resolves_no_relative_name(root):
    """A copy keeps the names of the directory it was written in: none is resolved beside
    the copy (a same-named spec there is not the one that ran); the document's own copy of
    the spec content decides."""
    imp = root / "results" / "imported"
    imp.mkdir(parents=True)
    (imp / "spec.json").write_text(_spec("div"))  # a decoy beside the copy
    (root / "spec.json").write_text(_spec("div"))  # and one at the study root
    (imp / "x-0123abcd.json").write_text(_doc("spec.json"))
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    c = _git(root, "rev-parse", "--short", "HEAD")
    f = _check(root, c, "results/imported/x-0123abcd.json")
    assert not f.stale and f.real == []


def test_named_path_rule():
    assert named_path("results/eval/x.json", "../../spec.json") == "spec.json"
    assert named_path("x.json", "spec.json") == "spec.json"
    assert named_path("/a/b/x.json", "c/s.json") == "/a/b/c/s.json"
    assert named_path("results/eval/x.json", "/abs/spec.json") == "/abs/spec.json"
    assert named_path("results/imported/x.json", "spec.json") is None
    assert named_path("/s/results/imported/x.json", "/abs/spec.json") == "/abs/spec.json"
    assert named_path("x.json", "") is None and named_path("x.json", None) is None
    assert is_imported_copy("/s/results/imported/x.json")
    assert not is_imported_copy("results/imported/sub/x.json")
