"""The template's tracked files are fit to publish: no host names, home or data paths,
logins, internal identifiers or private project names, and no file over 1 MB.

The patterns are assembled from pieces so this file does not match them itself (nor a
repository-wide scan that uses the same list)."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 1 << 20
# directories that are never part of the template, if the tree is scanned without git
UNTRACKED = {".git", "build", "flavors", "__pycache__", "sim_build", ".pytest_cache",
             ".ruff_cache"}


def _p(*pieces: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile("".join(pieces), flags)


IC = re.IGNORECASE
FORBIDDEN: dict[str, re.Pattern[str]] = {
    "home path": _p(r"(?<![\w.])/", r"home/"),
    "data path": _p(r"(?<![\w.])/", r"data/"),
    "workspace path": _p(r"Documents/", r"AgentSparse"),
    "conda prefix": _p(r"mini", r"forge3"),
    "private marker": _p(r"\bPRI", r"VATE\b"),
    "paper snapshot tag": _p(r"fpt", r"26", flags=IC),
    "work package id": _p(r"\bwp", r"/[A-Za-z0-9]"),
    "review id": _p(r"\brv", r"_[A-Za-z0-9]+|\breview [A-Z]", r"[0-9]+\b"),
    "package id": _p(r"\bp[0-9]", r"[A-Z]\b"),
    "working-note number": _p(r"\b[Nn]otes? ", r"[0-9]{2,3}\b"),
    "working notes": _p(r"Agent", r"_Output"),
    "internal roles": _p(r"\bthe own", r"er\b|orchest", r"rator", flags=IC),
}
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


# a commit hash quoted in prose, e.g. `1238714`: the internal history is not published
HASH = _p(r"`[0-9a-f]{7,", r"12}`")


def tracked() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True,
                             text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        out = None
    if out is not None and out.returncode == 0 and out.stdout:
        return [ROOT / rel for rel in out.stdout.split("\0") if rel and (ROOT / rel).is_file()]
    return [p for p in ROOT.rglob("*")
            if p.is_file() and not UNTRACKED & set(p.relative_to(ROOT).parts)]


def test_tracked_files_hold_no_forbidden_strings():
    hits = []
    for path in tracked():
        data = path.read_bytes()
        if b"\0" in data:
            continue  # binary
        rel = path.relative_to(ROOT).as_posix()
        for n, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            for what, pat in FORBIDDEN.items():
                if pat.search(line):
                    hits.append(f"{rel}:{n}: {what}: {line.strip()[:100]}")
            hits += [f"{rel}:{n}: {what}" for what in hashed_hits(line)]
            if rel.endswith(".md"):
                for m in HASH.finditer(line):
                    word = m.group(0)
                    if re.search(r"[a-f]", word) and re.search(r"[0-9]", word):
                        hits.append(f"{rel}:{n}: commit hash: {word}")
    assert hits == [], "\n".join(hits)


def test_no_tracked_file_over_one_megabyte():
    big = [f"{p.relative_to(ROOT)}: {p.stat().st_size} bytes" for p in tracked()
           if p.stat().st_size > MAX_BYTES]
    assert big == [], big


def test_the_scan_catches_what_it_should():
    """The patterns match the strings they are for and leave ordinary prose alone."""
    must = ["/" + "home/user/x", "x /" + "data/y", "wp" + "/abc", "rv" + "_fix",
            "note" + " 78", "the own" + "er decides", "the orchest" + "rator",
            "~/mini" + "forge3/envs"]
    for text in must:
        assert any(p.search(text) for p in FORBIDDEN.values()), text
    fine = ["visibility = \"private\"", "an equivalence miter", "tests/data/x",
            "the researcher decides", "Python 3.12", "see section 2", "human-orchestrated"]
    for text in fine:
        assert not any(p.search(text) for p in FORBIDDEN.values()), text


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
