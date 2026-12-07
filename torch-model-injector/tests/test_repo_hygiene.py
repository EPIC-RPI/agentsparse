"""The tracked tree stays publishable: no run outputs (they are written outside the
repository and ignore rules keep them out), no large files, and no text that only means
something on the machines and in the notes this repository was developed with (host
names, a login, home or data paths, private project names, internal work ids, commit
hashes of other checkouts).

The patterns below are written so that this file does not match them itself (a character
class around one letter), and the names are held as digests; the scan covers every tracked
file, this one included."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LARGE = 1 << 20  # a tracked file this big is a run output or a model-derived dump

#: (name, pattern): each pattern is searched in every tracked text file.
FORBIDDEN = [
    # absolute home and data paths; yosys records its conda-forge build path in the
    # netlist fixtures' "creator" string, which names no person
    ("home path", re.compile(r"(?<![\w.~-])/hom[e]/(?!conda/feedstock_root/)")),
    ("data path", re.compile(r"(?<![\w.~-])/dat[a]/")),
    ("workspace path", re.compile(r"Documents/AgentSpars[e]|~/miniforg[e]3")),
    ("private marker", re.compile(r"\bPRIVAT[E]\b")),
    ("work id", re.compile(r"\bwp/[A-Za-z0-9]|\brv_[A-Za-z0-9]|\bp2[A-Z]{1,3}\d?\b")),
    ("review id", re.compile(r"[Rr]eview (?:[A-Z]\d|bg[A-Z])|\bbgIN[J]\b")),
    ("notes reference", re.compile(r"Docs/Agent_Outpu[t]|_desig[n]\.md|\battn_commo[n]\b")),
    ("study checkout path", re.compile(r"\bcase[s]/[a-z]")),
    ("process word", re.compile(
        r"\bthe owne[r]\b|\bowner(?:'s)? (?:decisio[n]|cleanu[p])|orchestrat[o]r"
        r"|\bcoordinato[r]\b|work packag[e]|\btrack [C]\b", re.I)),
    ("commit hash", re.compile(r"`(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,12}`")),
]
# Names that must never appear (the development site's machines, domain and login, and
# private or unpublished projects) are held as salted SHA-256 digests, the same ones as the
# framework's release check (agentsparse/scripts/release_hygiene.py, ``HASHED``), so this
# file names none of them. Kinds: ``word`` (any case, alone or as a part or a pair of
# parts of a compound), ``Word`` (exactly this case; the word in lower case is never a
# hit), ``host`` (letters, optionally a hyphenated pair, then digits), ``domain`` (a dotted
# name or any of its dot-suffixes).
SALT = "agentsparse-release-hygiene-1"
HASHED: dict[str, frozenset[str]] = {
    "word": frozenset({"72f053f81fa7463b8ecb", "9c7d3de989795645fd9c", "afcc9efc52a97acad13b",
                       "f4ae809d1a4d9a3af6b5"}),
    "Word": frozenset({"a381a5a3b72f1b6309ad"}),
    "host": frozenset({"46f8435fd1bcb3518985", "534c19a22b61688f6c63"}),
    "domain": frozenset({"43dce49207f49bf06485", "f5322b504fc7eda90b69"}),
}
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]|[A-Za-z0-9]")
_HOST = re.compile(r"([A-Za-z]+(?:-[A-Za-z]+)?)\d+")


def _digest(kind: str, word: str) -> str:
    return hashlib.sha256(f"{SALT}:{kind}:{word}".encode()).hexdigest()[:20]


def hashed_hits(line: str, hashed: dict[str, frozenset[str]] = HASHED) -> list[str]:
    """The kinds of stored name ``line`` holds (the name itself is never printed)."""
    out = []
    for tok in _TOKEN.findall(line):
        low = tok.lower()
        parts = [p for p in re.split(r"[-_.]", low) if p]
        words = {low, *parts,
                 *(a + s + b for a, b in zip(parts, parts[1:], strict=False) for s in "-_.")}
        if any(_digest("word", w) in hashed.get("word", ()) for w in words):
            out.append("an unpublished name")
        if any(_digest("Word", p) in hashed.get("Word", ())
               for p in {tok, *re.split(r"[-.]", tok)}):
            out.append("a prior project's name")
        hosts = (_HOST.fullmatch(c) for c in {low, *low.split(".")})
        if any(m and _digest("host", m.group(1)) in hashed.get("host", ()) for m in hosts):
            out.append("a site machine's name")
        labels = low.split(".")
        if any(_digest("domain", ".".join(labels[i:])) in hashed.get("domain", ())
               for i in range(len(labels) - 1)):
            out.append("a site domain")
    return list(dict.fromkeys(out))


SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _tracked() -> list[str]:
    """Tracked files relative to ROOT; every file under ROOT when this is not a git
    checkout (an exported copy is checked the same way)."""
    if shutil.which("git"):
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True,
                             text=True, timeout=60)
        if out.returncode == 0:
            return [line for line in out.stdout.splitlines() if line]
    files = []
    for top, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        files += [os.path.relpath(os.path.join(top, n), ROOT) for n in names]
    return files


def _texts():
    for rel in _tracked():
        path = ROOT / rel
        if not path.is_file():
            continue
        try:
            yield rel, path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue


def test_no_run_outputs_tracked():
    results = [p for p in _tracked() if p.startswith("docs/results/")]
    assert not results, f"run outputs in the repository (write them outside it): {results[:5]}"


def test_no_large_tracked_file():
    big = [p for p in _tracked() if (ROOT / p).is_file() and (ROOT / p).stat().st_size > LARGE]
    assert not big, f"tracked files over 1 MB: {big[:5]}"


def test_no_forbidden_text_in_the_tree():
    hits = []
    for rel, text in _texts():
        for n, line in enumerate(text.splitlines(), 1):
            for name, pat in FORBIDDEN:
                m = pat.search(line)
                if m:
                    hits.append(f"{rel}:{n}: {name}: {m.group(0)!r}")
            hits += [f"{rel}:{n}: {what}" for what in hashed_hits(line)]
    assert not hits, f"{len(hits)} forbidden pattern hits:\n" + "\n".join(hits[:40])


@pytest.mark.parametrize("text, name", [
    ("see /home" + "/someone/x", "home path"),
    ("branch wp" + "/abc", "work id"),
    ("as the own" + "er said", "process word"),
    ("injector `ab12" + "cd3`", "commit hash"),
])
def test_forbidden_patterns_catch_examples(text, name):
    assert any(n == name and p.search(text) for n, p in FORBIDDEN)


@pytest.mark.parametrize("text", ["tests/data/compare", "/home/conda/feedstock_root/build",
                                  "a miter of two circuits", "sha256 0123abcd"])
def test_forbidden_patterns_spare_ordinary_text(text):
    assert not any(p.search(text) for _, p in FORBIDDEN)


@pytest.mark.skipif(shutil.which("git") is None, reason="no git")
def test_new_run_outputs_are_ignored():
    for path in ("docs/results/x/out/t/a.json", "docs/results/new/run.samples.jsonl",
                 "runs/a.json", "studies/out/x.json"):
        out = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "--no-index", path],
                             capture_output=True, text=True, timeout=60)
        if out.returncode == 128:
            pytest.skip(f"not a git checkout ({out.stderr.strip()[:80]})")
        assert out.stdout.strip() == path, path


def test_every_tracked_shared_spec_states_its_law():
    """A shared spec file with ``quant`` names its linear law: one without it reads under
    today's default (``vllm``) although every such file written before that default
    meant ``div``, so the numbers beside it would no longer follow from it (the loader
    warns, ``sharedspec.LawNotStated``; a tracked file must not need the warning)."""
    from torch_model_injector.sharedspec import is_shared_spec

    lawless = []
    for rel, text in _texts():
        if not rel.endswith(".json"):
            continue
        try:
            raw = json.loads(text)
        except ValueError:
            continue
        quant = raw.get("quant") if is_shared_spec(raw) else None
        if isinstance(quant, dict) and "law" not in quant:
            lawless.append(rel)
    assert lawless == []


def test_hashed_names_are_found_in_every_form():
    """Made-up names stand in for the stored ones."""
    names = {"word": ["qzproj", "qzone-qztwo"], "Word": ["QZCAPS"], "host": ["qzhost", "qz-ws"],
             "domain": ["lab.qz.example"]}
    hashed = {k: frozenset(_digest(k, w) for w in ws) for k, ws in names.items()}
    bad = ["from QZProj's estimator", "runs/private-qzproj/x", "the qzone_qztwo work",
           "named QZCAPS here", "ssh qzhost7 now", "on qz-ws12.lab.qz.example",
           "mail x@lab.qz.example"]
    fine = ["qzcaps in lower case", "QZCAPS_MODULE is an identifier", "qzone alone",
            "qzhost without digits", "qz.example"]
    assert [t for t in bad if not hashed_hits(t, hashed)] == []
    assert [t for t in fine if hashed_hits(t, hashed)] == []


def test_the_stored_names_are_the_frameworks():
    """One list: the framework's release check beside this directory (the public
    repository's layout, or a workspace of sibling checkouts) holds the same digests."""
    import importlib.util

    script = ROOT.parent / "agentsparse" / "scripts" / "release_hygiene.py"
    if not script.is_file():
        pytest.skip("the framework's release check is not beside this directory")
    spec = importlib.util.spec_from_file_location("_release_hygiene", script)
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)
    assert rh.SALT == SALT
    for kind, digests in HASHED.items():
        assert digests == rh.HASHED[kind], kind
