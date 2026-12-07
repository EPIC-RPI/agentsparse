"""What a public tree of AgentSparse must not hold, as one function over a directory.

:func:`check` reads every file of a tree (git's tracked files when the directory is inside a
git work tree, else every file under it but caches and what a ``.gitignore`` ignores;
:func:`files_of`) and returns one ``path:line: what`` per hit:

- **this machine** (read at run time, so this file names none): its host names, any host
  of its DNS domain, the login, and the site's other hosts (``$ASP_HYGIENE_HOSTS``, the
  site file's ``hygiene_hosts``) when they are given;
- **absolute home and data paths** (``/home/<name>``, ``/data/<name>`` and their other
  spellings; :data:`HOST_DIR`), but for the made-up ones :data:`ALLOWED` lists;
- **the deny-list** (:data:`DENY`, :data:`HASHED`): the workspace path, a personal conda
  prefix, internal ids (work branches, review branches, review and audit labels, critique
  and friction ids, scratch-package names), an owner named by role, secrets, the private GitHub
  organisation's URLs other than the public repository's, and the names of unpublished or
  private projects and of the site's machines. Those names are stored as salted SHA-256
  digests of the normalised word (:func:`_digest`), so this file names none of them and
  needs no site file; the formal-verification term "miter" is never a hit (only the word
  in capitals, or a path component that is exactly that word, is);
- **files over** :data:`MAX_BYTES` (1 MB), but for :data:`LARGE_ALLOWED`.

Each pattern is written so it does not match its own source text (a character class
around one letter, an escaped dot), so this file and its tests pass their own check.

    python scripts/release_hygiene.py [DIR ...]      # exit 1 and one line per hit

The export runs it over the assembled public tree (the three top directories); the
``ci`` tier runs it over this repository (``tests/test_release_hygiene.py``).
"""

from __future__ import annotations

import bz2
import contextlib
import getpass
import gzip
import hashlib
import io
import lzma
import os
import re
import socket
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A personal or scratch directory: /home (and /home2, ...), /data, /Users, /scratch, /mnt
# followed by a name, or /root. It counts at the start of a token (after a space, a quote,
# ``=``, ``:``, ``>``, ``|``, ``@``, ``!``, ``*``, a bracket, a comma), glued to a flag of
# any length (``-I/home/x``, ``-isystem/home/x``, ``--include=/home/x``), after ``file://``,
# and JSON-escaped (``\/home\/x``); not inside a longer path, a URL's path
# (``https://example.org/home/x``), a ``~`` path or a placeholder (``/data/<user>/...``).
# Widened 2026-11-28 after two reviews found each of those forms passing; 2026-11-29 (a
# third): doubled slashes (``/home//u``), the roots in any case (``/HOME/u``), URL-encoded
# (``%2Fhome%2Fu``), and after ``#``, ``&`` or ``+``; then a ``./`` step (``/home/./u``).
_ROOTS = r"(?i:home\d*|data|users|scratch|mnt)"
_START = r"(?:(?<![^\s\"'`=:(\[{,;>|@!*#&+])|(?<=-[A-Za-z])|(?<=file://))"
HOST_DIR = re.compile(
    rf"{_START}(?:/{_ROOTS}/+(?:\./+)*(?!<)[A-Za-z0-9_][\w.-]*|/(?i:root)(?=/|\b))"
    rf"|\\/{_ROOTS}\\/(?!<)[A-Za-z0-9_][\w.-]*|\\/root\\/"
    rf"|(?i:%2F){_ROOTS}(?i:%2F)+(?!<)[A-Za-z0-9_][\w.-]*")
# a path glued to a multi-letter flag (``-isystem/home/x``): the path is group 1
FLAG_DIR = re.compile(rf"(?<![\w/])-{{1,2}}[A-Za-z][\w-]*=?"
                      rf"(/{_ROOTS}/(?:\./+)*(?!<)[A-Za-z0-9_][\w.-]*)")


def dir_hits(line: str) -> list[str]:
    """The personal-directory paths in ``line`` (:data:`HOST_DIR`, :data:`FLAG_DIR`)."""
    return [m.group(0) for m in HOST_DIR.finditer(line)] + [
        m.group(1) for m in FLAG_DIR.finditer(line)]
# Where conda-forge builds its tools: in the version line yosys prints, never a path here.
# Only this exact prefix is exempt (2026-11-29, a review: any /home/conda path was).
BUILD_FARM = ("/home/conda/feedstock_root/",)


def _without_build_farm(line: str) -> str:
    for f in BUILD_FARM:
        line = line.replace(f, "<conda-build>/")
    return line

# Made-up absolute paths, allowed by file and exact string, each with its reason: anything
# else in the same file still fails.
ALLOWED: dict[str, tuple[frozenset[str], str]] = {
    "docs/getting-started.md": (frozenset({"/data/agentsparse"}),
                                "an example install prefix for a shared workstation"),
    "docs/site-setup.md": (frozenset({"/data/agentsparse"}),
                           "the same example install prefix"),
    "tests/test_dossier_declared.py": (frozenset({"/data/someone", "/home/u", "/data/u"}),
                                       "paths the dossier must shorten or keep out"),
    "tests/test_guardrails.py": (frozenset({"/home/someone", "/Users/other"}),
                                 "foreign paths the guardrail must flag"),
    "tests/test_package_hygiene.py": (frozenset({"/data/qzuser", "/data/x", "/home/./u",
                                                 "/home/collab", "/home/conda", "/home/u",
                                                 "/home2/u", "/mnt/u", "/root",
                                                 "/scratch/u"}),
                                      "this check's own made-up examples"),
    "tests/test_record_host_paths.py": (frozenset({"/data/someone", "/data/lib", "/home/li",
                                                   "/data/li"}),
                                        "paths the record writer must neutralise"),
    "tests/test_test_tiers.py": (frozenset({"/home/someone"}),
                                 "a made-up HOME for the tiers' environment"),
    "agentsparse/results/scrub.py": (frozenset({"/data/x"}),
                                     "an example form in the scrubber's docstring"),
}
# the examples the self-tests (tests/test_package_hygiene.py) use
SELF_EXAMPLES = frozenset({"/root", "/home/x", "\\/home\\/x", "/home/collab",
                           "/home/collab/include", "/data/x", "/home2/u", "/scratch/u",
                           "/mnt/u", "/root/", "/home/collab/env", "/home/u",
                           "/home/conda", "/home//u", "/HOME/u", "%2Fhome%2Fu",
                           "/home/u/x", "/home/u/inc", "/home/./u"})
# this file names every allowed string in the list above
ALLOWED["scripts/release_hygiene.py"] = (
    frozenset().union(*(v[0] for v in ALLOWED.values())) | SELF_EXAMPLES,
    "this check's own made-up examples, and the allowlist itself")


def _machine() -> tuple[list[str], str]:
    """``(names, domain)``: this machine's host names (fully qualified, as
    ``gethostname`` gives it, and its first label) and its DNS domain (the fully qualified
    name less its first label, when that leaves two labels or more)."""
    names, fqdn = set(), ""
    for get in (socket.getfqdn, socket.gethostname):
        try:
            n = get()
        except OSError:
            continue
        if n and not n.startswith("localhost"):
            names |= {n, n.split(".")[0]}
            fqdn = n if n.count(".") > fqdn.count(".") else fqdn
    domain = fqdn.split(".", 1)[1] if fqdn.count(".") >= 2 else ""
    return sorted((n for n in names if len(n) >= 3), key=len, reverse=True), domain


GENERIC_LOGINS = frozenset({"runner", "runneradmin", "root", "user", "ubuntu", "admin", "test",
                            "tester", "build", "builder", "jenkins", "docker", "nobody",
                            "vscode", "codespace", "circleci", "gitlab"})


def _identity_patterns() -> list[tuple[re.Pattern[str], str]]:
    """What names this machine: its host names (no letter or digit beside them), any host
    of its domain (``<label>.<domain>``; the domain itself as well), and the login
    wherever no letter is beside it (``/data/<login>``, ``pytest-of-<login>``)."""
    names, domain = _machine()
    pats = [(re.compile(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])"), "a host name")
            for n in names]
    if domain:
        pats.append((re.compile(rf"(?<![A-Za-z0-9-]){re.escape(domain)}(?![A-Za-z0-9-])"),
                     "the host's domain"))
    login = getpass.getuser()
    # a service account's name is an ordinary word that names nobody and that prose uses
    # ("the runner passes ASP_SEED": the hosted CI's login is ``runner``, found 2026-11-26)
    if len(login) >= 3 and login.lower() not in GENERIC_LOGINS:
        pats.append((re.compile(rf"(?<![A-Za-z]){re.escape(login)}(?![A-Za-z])", re.I),
                     "the login name"))
    pats += [(re.compile(rf"(?<![A-Za-z0-9]){p}(?![A-Za-z0-9])", re.I), "a host of this site")
             for p in site_host_patterns()]
    return pats


HOSTS_ENV = "ASP_HYGIENE_HOSTS"


def site_host_patterns() -> list[str]:
    """The site's other machines, as regular expressions, from ``$ASP_HYGIENE_HOSTS``
    (comma-separated) and the site config's ``hygiene_hosts`` (a list): short names that
    neither this machine's names nor its DNS domain give (``ssh <name>``). They come from the
    host, never from the tree, so the public repository names none of them."""
    # commas separate patterns, not a ``{m,n}`` inside one
    out = [p.strip() for p in re.split(r",(?![^{]*\})", os.environ.get(HOSTS_ENV, ""))
           if p.strip()]
    try:
        from agentsparse.hwtools.site import load_site

        site = load_site().get("hygiene_hosts") or []
    except Exception:  # noqa: BLE001 - no site config is the common case
        site = []
    return out + [str(p) for p in site if str(p).strip()]


def _texts(data: bytes) -> list[str]:
    """What a file says, to search: its text; a binary file's bytes one character each
    (a name or path in it is found as it is stored), and with it the members of a zip
    archive (``.npz``, ``.xo``) and a UTF-16 text. 2026-11-28: a binary file was
    skipped whole."""
    if b"\0" not in data and not data.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00")):
        return [data.decode("utf-8", "replace")]
    out = [data.decode("latin-1")]
    for magic, unpack in ((b"\x1f\x8b", gzip.decompress), (b"BZh", bz2.decompress),
                          (b"\xfd7zXZ\x00", lzma.decompress)):
        if data.startswith(magic):
            with contextlib.suppress(OSError, EOFError, ValueError, lzma.LZMAError):
                out += _texts(unpack(data))
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        out.append(data.decode("utf-16", "replace"))
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for name in zf.namelist():
                out += [name] + _texts(zf.read(name))
    return out


def problems(paths: list[str], root: Path = ROOT, *, host_dirs: bool = True,
             allowed: dict[str, tuple[frozenset[str], str]] | None = None) -> list[str]:
    """``path:line: what`` for each line that names a machine (``host_dirs``: also any
    absolute home or ``/data`` path); a path ``allowed`` lists for that file is skipped.
    A binary file is searched too (:func:`_texts`), its "lines" being runs between
    newlines of its bytes."""
    pats = _identity_patterns()
    out = []
    for p in paths:
        ok = (allowed or {}).get(p, (frozenset(), ""))[0]
        for text in _texts((root / p).read_bytes()):
            for i, line in enumerate(text.splitlines(), 1):
                hits = [h for h in dict.fromkeys(dir_hits(_without_build_farm(line)))
                        if h not in ok] \
                    if host_dirs else []
                hits += [what for pat, what in pats if pat.search(line)]
                if hits:
                    out.append(f"{p}:{i}: {', '.join(dict.fromkeys(hits))}")
    return out


# The deny-list: (name, pattern). Each pattern avoids matching its own text in this file.
DENY: list[tuple[str, re.Pattern[str]]] = [
    ("the workspace path", re.compile(r"Document[s][/\\]+AgentSparse")),
    ("a personal conda prefix", re.compile(r"~/miniforg[e]3")),
    ("a work-branch id", re.compile(r"(?<![\w.-])w[p]/[A-Za-z0-9]")),
    ("a review-branch id", re.compile(r"(?<![\w.-])r[v]_[A-Za-z][A-Za-z0-9]+")),
    ("a review label", re.compile(
        r"\b(?:[Rr]e-)?[Rr]evie[w] (?:[FNR]\d+[a-z]?|finding \d+)\b|\b[Rr]evie[w] of "
        r"\d{4}-\d\d-\d\d \([FR]\d+\)|\b[Aa]udi[t] \d+\b|\b[Ff]rictio[n] F\d+|"
        r"tools-critiqu[e]|\bpLC[F]\d|\bWav[e]-\d\b")),
    ("a scratch-package id", re.compile(r"\bp2[A-Z][A-Za-z0-9]*\b|\bp2[a-z]\d\b")),
    ("an owner named by role", re.compile(r"\bthe owne[r]\b", re.I)),
    ("the private organisation's URL", re.compile(
        r"github\.com[/:]EPIC-RP[I]/(?!agentsparse(?:\.git)?(?![\w.-]))[\w.-]+")),
    ("a secret", re.compile(
        r"\bhf_[A-Za-z0-9]{30,}|\bgh[pousr]_[A-Za-z0-9]{30,}|github_pa[t]_[A-Za-z0-9_]{20,}"
        r"|\bAKI[A][0-9A-Z]{16}\b|\bxox[abprs]-[A-Za-z0-9-]{10,}|\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}"
        r"|\bAIz[a][0-9A-Za-z_-]{35}|-----BEGIN (?:[A-Z]+ )?PRIVATE KE[Y]-----"
        r"|\b(?:api_key|apikey|secret|password|passwd)\s*[:=]\s*[\"'][^\"'\s<>{}$]{6,}[\"']",
        re.I)),
]

# Names a public tree must not hold, as salted digests (:func:`_digest`) by kind:
#   word   a word, any case (and each part of a word joined by - _ ., and each two adjacent
#          parts): unpublished or private project names, the site's login;
#   Word   a word in exactly this case: a prior project's name (the formal-verification
#          term in lower case is never a hit);
#   path   a path component that is exactly the word, any case;
#   host   letters (optionally a hyphenated pair) followed by digits, the digits dropped
#          (a numbered machine name), any case;
#   domain a dotted name or any of its dot-suffixes, lower case.
SALT = "agentsparse-release-hygiene-1"
HASHED: dict[str, frozenset[str]] = {
    "word": frozenset({"72f053f81fa7463b8ecb", "9c7d3de989795645fd9c", "afcc9efc52a97acad13b",
                       "f4ae809d1a4d9a3af6b5"}),
    "Word": frozenset({"a381a5a3b72f1b6309ad"}),
    "path": frozenset({"8c3997da91194cd88b4a"}),
    "host": frozenset({"46f8435fd1bcb3518985", "534c19a22b61688f6c63"}),
    "domain": frozenset({"43dce49207f49bf06485", "f5322b504fc7eda90b69"}),
}
DIGEST_LEN = 20


def _digest(kind: str, word: str) -> str:
    """The salted digest a name of ``kind`` is stored as (:data:`HASHED`)."""
    return hashlib.sha256(f"{SALT}:{kind}:{word}".encode()).hexdigest()[:DIGEST_LEN]


_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]|[A-Za-z0-9]")
_PIECES = re.compile(r"[-_.]")
_HOST = re.compile(r"([A-Za-z]+(?:-[A-Za-z]+)?)\d+")
_COMPONENT = re.compile(r"(?:(?<=[/\\])|^)([A-Za-z0-9._-]+)(?=[/\\])|(?<=[/\\])([A-Za-z0-9._-]+)")


def hashed_hits(line: str, hashed: dict[str, frozenset[str]] | None = None) -> list[str]:
    """The kinds of :data:`HASHED` name ``line`` holds (no word is ever printed)."""
    hashed = HASHED if hashed is None else hashed
    out: list[str] = []
    for tok in _TOKEN.findall(line):
        low = tok.lower()
        pieces = [p for p in _PIECES.split(low) if p]
        words = {low, *pieces, *(a + sep + b for a, b in zip(pieces, pieces[1:], strict=False)
                                 for sep in "-_.")}
        if any(_digest("word", w) in hashed.get("word", ()) for w in words):
            out.append("an unpublished name")
        # the exact-case word alone or between - and . (an identifier's _ part is not)
        if any(_digest("Word", p) in hashed.get("Word", ())
               for p in {tok, *re.split(r"[-.]", tok)}):
            out.append("a prior project's name")
        hosts = (_HOST.fullmatch(c) for c in {low, *low.split(".")})
        if any(m and _digest("host", m.group(1)) in hashed.get("host", ()) for m in hosts):
            out.append("a site machine's name")
        if "." in low:
            parts = low.split(".")
            if any(_digest("domain", ".".join(parts[i:])) in hashed.get("domain", ())
                   for i in range(len(parts) - 1)):
                out.append("a site domain")
    for m in _COMPONENT.finditer(line):
        comp = (m.group(1) or m.group(2) or "").lower()
        if comp and _digest("path", comp) in hashed.get("path", ()):
            out.append("a prior project's name in a path")
    return list(dict.fromkeys(out))


MAX_BYTES = 1_000_000
# TEMPORARY, pending the decision on the run records inside the package (where they live,
# a release decision): the two records files the memory-path fit scripts read. Remove when moved.
LARGE_ALLOWED = frozenset({
    "agentsparse/harness/memory_path/slices/results/records.jsonl",
    "agentsparse/harness/memory_path/example/results/records.jsonl",
})


def _rel(p: str) -> str:
    """``p`` as a path of this repository: an assembled export holds it under
    ``agentsparse/`` (the sibling packages keep their own names)."""
    return p[len("agentsparse/"):] if p.startswith("agentsparse/agentsparse/") or (
        p.startswith("agentsparse/") and not (ROOT / p).exists()
        and (ROOT / p[len("agentsparse/"):]).exists()) else p


CACHE_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
CACHE_SUFFIXES = (".pyc", ".pyo")


def _git_lines(args: list[str], cwd: Path) -> list[str] | None:
    """NUL-separated output of a git command, or None when git is missing or fails."""
    try:
        out = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=True,
                             timeout=120).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return [p for p in out.decode().split("\0") if p]


def _not_ignored(root: Path) -> list[str] | None:
    """The files under ``root`` (not a git work tree) that no ``.gitignore`` in it or above
    it ignores, by git's own rules: a throwaway git directory whose work tree is the
    highest ancestor holding a ``.gitignore``, listing the untracked files of ``root``
    with the standard exclusions (the user's global excludes file left out). None when
    git is missing."""
    top = root
    for d in (root, *root.parents):
        if (d / ".gitignore").is_file():
            top = d
    with tempfile.TemporaryDirectory() as gd:
        if _git_lines(["init", "-q", "--bare", gd], root) is None:
            return None
        rel = root.relative_to(top).as_posix()
        got = _git_lines([f"--git-dir={gd}", f"--work-tree={top}", "-c",
                          f"core.excludesFile={os.devnull}", "ls-files", "-z", "--others",
                          "--exclude-standard", "--", "." if rel == "." else rel], top)
    if got is None:
        return None
    return [p if rel == "." else p[len(rel) + 1:] for p in got]


def files_of(root: Path) -> list[str]:
    """The files of ``root`` as POSIX paths relative to it: git's tracked files when
    ``root`` is anywhere inside a git work tree (the package directory of the single
    public repository is one level below its root); else every file under it but caches
    (:data:`CACHE_DIRS`, :data:`CACHE_SUFFIXES`) and what a ``.gitignore`` in or above it
    ignores. A directory git tracks nothing of is read as a plain one."""
    root = Path(root).resolve()
    inside = _git_lines(["rev-parse", "--is-inside-work-tree"], root)
    if inside and inside[0].strip() == "true":
        tracked = _git_lines(["ls-files", "-z", "--", "."], root)
        if tracked:
            return tracked
    found = _not_ignored(root)
    if found is None:  # no git at all: the caches only
        found = []
        for d, dirs, names in os.walk(root):
            dirs[:] = [x for x in dirs if x not in CACHE_DIRS]
            found += [(Path(d) / n).relative_to(root).as_posix() for n in names]
    return sorted(p for p in found
                  if not p.endswith(CACHE_SUFFIXES) and CACHE_DIRS.isdisjoint(p.split("/")))


def deny_problems(paths: Iterable[str], root: Path = ROOT, *,
                  hashed: dict[str, frozenset[str]] | None = None,
                  skip: tuple[str, ...] = (),
                  large_allowed: frozenset[str] = LARGE_ALLOWED,
                  max_bytes: int = MAX_BYTES) -> list[str]:
    """``path:line: what`` for each deny-list hit (:data:`DENY`, :data:`HASHED`) and each
    file over ``max_bytes`` (``path: what``)."""
    out = []
    for p in paths:
        f = Path(root) / p
        if f.is_symlink() or not f.is_file():
            continue
        rel = _rel(p)
        data = f.read_bytes()
        if len(data) > max_bytes and rel not in large_allowed:
            out.append(f"{p}: a file of {len(data):,} bytes (over {max_bytes:,})")
        if rel.startswith(skip):
            continue
        for text in _texts(data):
            for i, line in enumerate(text.splitlines(), 1):
                hits = [name for name, pat in DENY if pat.search(line)]
                hits += hashed_hits(line, hashed)
                if hits:
                    out.append(f"{p}:{i}: {', '.join(dict.fromkeys(hits))}")
    return out


def check(root: str | Path, paths: list[str] | None = None) -> list[str]:
    """Everything this module looks for, over the files of ``root`` (:func:`files_of`):
    this machine and absolute home or data paths (:func:`problems`, with
    :data:`ALLOWED`), the deny-list and the size cap (:func:`deny_problems`)."""
    root = Path(root)
    paths = files_of(root) if paths is None else paths
    allowed = {p: ALLOWED[_rel(p)] for p in paths if _rel(p) in ALLOWED}
    return problems(paths, root, allowed=allowed) + deny_problems(paths, root)


def main(argv: list[str] | None = None) -> int:
    dirs = (argv if argv is not None else sys.argv[1:]) or [str(ROOT)]
    found = [f"{d}: {hit}" for d in dirs for hit in check(d)]
    print("\n".join(found) if found else "release hygiene: nothing found")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
