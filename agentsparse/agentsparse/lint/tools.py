"""S11 tool runs: Verilator ``--lint-only -Wall`` and ``verible-verilog-format``.

Both are looked up through the site config (``verilator``, ``verible_format``), then
``PATH``; an absent tool is a note in the report, never a violation.

Pitfall encoded here: cocotb verilates with ``--vpi --public-flat-rw``, which keeps every
signal whole, so a vector computed from its own elements (a prefix tree kept in one array,
``assign t[i] = t[i-1] | x[i]``) stops the simulation build with UNOPTFLAT while a plain
``--lint-only`` accepts it (Verilator splits the variable there). Lint passes
``--public-flat-rw`` in a second pass and takes its UNOPTFLAT, so S11 reports what
the build will reject (the second pass alone would hide UNUSED* warnings).

Pitfall encoded here: verible-verilog-format cannot parse some valid files (an ``ifdef``
around an ``always_ff`` header, for one). It then prints "syntax error" on stderr, echoes
the input unchanged and exits 0, so ``--verify`` passes vacuously. A file verible cannot
parse is reported as a note ("format not checked"), not as formatted. On some files it
parses, verible's own check of its output fails ("Formatted output is lexically different
from the input. Please file a bug."): it then also echoes the input and exits 0. That file
is a note naming it and verible's message (its format is not checked), never a silent
pass; it is no finding, since the author cannot clear a formatter's bug.

Pitfall encoded here: the formatter's output changes between verible releases, so an older
build reformats RTL that the checked-in sources and the template were formatted with, and
every file would fail S11. A build older than ``VERIBLE_MIN`` is skipped with a note (lint,
``asp check``), never trusted. Release builds print ``v0.0-3667-g88d12889``; the conda-forge
build prints ``<unknown-git-version>`` and ``Commit 2024-06-10``, so both the build number
and the commit date are read. A version that cannot be read is used as it is.
"""

from __future__ import annotations

import difflib
import functools
import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from agentsparse.hwtools import launch, site

T = TypeVar("T")
R = TypeVar("R")

# -- parallel runs and the result cache ----------------------------------------------------
#
# Every tool run of lint is per file (Verilator's tree, its two -Wall passes, verible) or
# per module (yosys's netlist for S6/S14/S15), and independent: they run JOBS at once and
# their results are kept in a cache keyed on everything the run reads: the file's bytes,
# the bytes of every file in its include and library directories, the tool's binary and
# version, and the arguments. An unchanged study is then read from the cache (no tool
# runs); any edit to a file it reads, a header, the library or the tool runs it again.
# The cache of a study is build/lint-cache/ (ASP_LINT_CACHE=0 turns it off, ASP_LINT_JOBS
# sets the parallelism; --files mode caches only when ASP_LINT_CACHE names a directory).

CACHE_ENV = "ASP_LINT_CACHE"
JOBS_ENV = "ASP_LINT_JOBS"
CACHE_KEEP_DAYS = 14  # entries not read for this long are deleted at the next run
_SOURCE_SUFFIXES = (".sv", ".svh", ".v", ".vh", ".vlt", ".h", ".hpp", ".cpp")
_cache_dir: Path | None = None
_dir_digests: dict[str, str] = {}
_file_digests: dict[tuple[str, int, int], str] = {}
_tool_ids: dict[str, str] = {}


def jobs() -> int:
    """How many tool runs lint starts at once (``ASP_LINT_JOBS``, default up to 16)."""
    try:
        return max(1, int(os.environ.get(JOBS_ENV, "") or min(16, os.cpu_count() or 1)))
    except ValueError:
        return 1


def pmap(fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """``[fn(x) for x in items]`` with up to :func:`jobs` runs at once (each starts a tool
    process), results in order."""
    items = list(items)
    n = min(jobs(), len(items))
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=n) as pool:
        return list(pool.map(fn, items))


def use_cache(directory: Path | None) -> None:
    """Cache lint's tool results in ``directory`` (None: no cache) for this process;
    ``ASP_LINT_CACHE=0`` keeps it off, another value of it names the directory."""
    global _cache_dir
    env = os.environ.get(CACHE_ENV)
    if env == "0":
        directory = None
    elif env:
        directory = Path(env)
    _cache_dir = Path(directory) if directory else None
    _dir_digests.clear()
    if _cache_dir is not None:
        _prune(_cache_dir)


def _prune(directory: Path) -> None:
    cutoff = time.time() - CACHE_KEEP_DAYS * 86400
    try:
        for f in directory.glob("*/*.json.gz"):
            if f.stat().st_atime < cutoff and f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
    except OSError:
        pass


def file_digest(path: Path) -> str:
    """sha256 of a file's bytes (memoised on path, size and mtime)."""
    try:
        st = Path(path).stat()
    except OSError:
        return "missing"
    key = (str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
    if key not in _file_digests:
        _file_digests[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _file_digests[key]


def dir_digest(directory: Path) -> str:
    """sha256 over the names and bytes of every source file under ``directory``."""
    d = Path(directory).resolve()
    if str(d) not in _dir_digests:
        h = hashlib.sha256()
        if d.is_dir():
            for f in sorted(p for p in d.rglob("*") if p.suffix in _SOURCE_SUFFIXES
                            and p.is_file()):
                h.update(str(f.relative_to(d)).encode() + b"\0" + file_digest(f).encode())
        _dir_digests[str(d)] = h.hexdigest()
    return _dir_digests[str(d)]


def tool_id(exe: str | None) -> str:
    """A tool's identity in a cache key: its path, size, modification time and version."""
    if not exe:
        return "absent"
    if exe not in _tool_ids:
        try:
            st = Path(exe).stat()
            stamp = f"{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            stamp = "?"
        _tool_ids[exe] = f"{exe}:{stamp}:{version(exe)}"
    return _tool_ids[exe]


def cache_key(kind: str, *, files: Sequence[Path] = (), dirs: Sequence[Path] = (),
              tool: str | None = None, extra: Any = None) -> str:
    parts = {"kind": kind, "files": [[str(Path(f).resolve()), file_digest(f)] for f in files],
             "dirs": [[str(Path(d).resolve()), dir_digest(d)] for d in dirs],
             "tool": tool_id(tool), "extra": extra, "lint": _LINT_CODE}
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def cached(kind: str, key: str, compute: Callable[[], Any],
           dump: Callable[[Any], Any] = lambda v: v,
           load: Callable[[Any], Any] = lambda v: v) -> Any:
    """``compute()``, or its result from the cache under ``key`` (``dump``/``load``
    convert to and from JSON)."""
    if _cache_dir is None:
        try:
            return compute()
        except _NoCache as nc:
            return nc.value
    path = _cache_dir / kind / f"{key}.json.gz"
    if path.is_file():
        try:
            with gzip.open(path, "rt") as fh:
                value = json.load(fh)
            os.utime(path)  # recently used: kept by the pruning
            return load(value)
        except (OSError, ValueError, EOFError):
            path.unlink(missing_ok=True)
    try:
        value = compute()
    except _NoCache as nc:  # a tool that did not run: the result stands, it is not kept
        return nc.value
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as raw, gzip.open(raw, "wt") as fh:
            json.dump(dump(value), fh)
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError):
        pass  # a result that cannot be kept is simply not cached
    return value


class _NoCache(Exception):  # noqa: N818 - a signal, not an error
    """Raised by a computation whose result must not be cached (a tool that did not run);
    carries the result."""

    def __init__(self, value: Any) -> None:
        super().__init__("not cached")
        self.value = value


def _code_digest() -> str:
    """The lint package's own sources: a changed rule or runner invalidates the cache."""
    h = hashlib.sha256()
    here = Path(__file__).parent
    for f in sorted(here.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


_LINT_CODE = _code_digest()

VERILATOR_MSG = re.compile(
    r"^%(Warning|Error)(?:-([A-Z0-9_]+))?: ([^:\n]+):(\d+):(?:\d+:)?\s*(.*)$", re.MULTILINE
)


# The verible build the repository's RTL is formatted with (conda-forge verible
# 0.0_3667_g88d12889, commit 2024-06-10); older builds are not used for S11.
VERIBLE_MIN = (3667, "2024-06-10")
_VERIBLE_BUILD = re.compile(r"\bv?0\.0[-_](\d+)(?:[-_]g[0-9a-f]+)?")
_VERIBLE_DATE = re.compile(r"^Commit\s+(\d{4}-\d{2}-\d{2})", re.MULTILINE)

# Warnings taken from the --public-flat-rw pass (the cocotb build's view of the design).
PUBLIC_ONLY = ("UNOPTFLAT",)


def find(name: str, binary: str) -> str | None:
    path = site.tool_path(name)
    if path:
        return path
    return shutil.which(binary, path=site.subprocess_env().get("PATH"))


def verilator(files: list[Path], incdirs: list[Path], libdirs: list[Path],
              packages: Callable[[Path], list[Path]] | None = None,
              below: Callable[[Path], list[Path]] | None = None) -> tuple[
    list[tuple[Path, int, str]], list[str], str | None
]:
    """Lint each file as its own top. Returns (findings, notes, tool path or None). A
    Verilator that is found but does not run (``--version`` fails: a crash, a licence
    or library error) is treated as absent, with a note: its failure is no finding in the
    study's files. ``packages(file)``: the package files to give ahead of the file
    (:meth:`.pkgs.Packages.for_verilator`; default: the vendored packages it needs).
    ``below(file)``: the files of our own modules under it (:meth:`.pkgs.Packages.below`),
    so a vendored cell there brings the waiver file too."""
    exe = find("verilator", "verilator")
    if not exe:
        return [], ["S11: verilator not found (site config `verilator`, PATH); Verilator lint "
                    "skipped"], None
    broken = verilator_broken(exe)
    if broken:
        return [], [f"S11: verilator at {exe} does not run ({broken}); Verilator lint "
                    "skipped"], None
    findings: dict[tuple[str, int, str], tuple[Path, int, str]] = {}
    notes: list[str] = []
    flags = [f"-I{d.resolve()}" for d in incdirs] + [
        a for d in libdirs for a in ("-y", str(d.resolve()))
    ]
    from agentsparse.harness import lib

    # When a file of the design instantiates a vendored library cell, every file gets the
    # waiver file for warnings inside the vendored files (a parent elaborates the cell
    # too; agentsparse.harness.lib.verilator_config).
    config = [str(c) for c in lib.verilator_config(lib.used_by(files))]

    def one(f: Path) -> tuple[list[tuple[str, int, str]], list[str]]:
        f = f.resolve()  # verilator runs in the file's directory
        # The packages the file needs come first: -y finds a module by its file name,
        # never a package in an order Verilator accepts (lzc.sv: cf_math_pkg not found;
        # lint/pkgs.py).
        pkgs = [str(p) for p in (packages(f) if packages else lib.packages_for([f]))]
        cfg = config or [str(c) for c in lib.verilator_config(
            lib.used_by([f, *below(f)]) if below else [])]
        base = ["--lint-only", "-Wall", "--top-module", f.stem, *flags, *cfg, *pkgs,
                str(f)]
        key = cache_key("verilator", files=[f, *map(Path, cfg), *map(Path, pkgs)],
                        dirs=[*incdirs, *libdirs], tool=exe, extra=base)
        return cached("verilator", key, lambda: _verilator_one(f, base, exe),
                      dump=lambda v: v, load=lambda v: ([tuple(x) for x in v[0]], v[1]))

    for found, file_notes in pmap(one, files):
        for path, line, label in found:
            findings.setdefault((path, int(line), label), (Path(path), int(line), label))
        notes += [n for n in file_notes if n not in notes]
    return list(findings.values()), notes, exe


def _verilator_one(f: Path, base: list[str], exe: str
                   ) -> tuple[list[tuple[str, int, str]], list[str]]:
    """The two Verilator passes of one file: its findings (path, line, label) and notes."""
    findings: dict[tuple[str, int, str], tuple[str, int, str]] = {}
    notes: list[str] = []
    # Pass 1, plain -Wall: every warning. Pass 2 with --public-flat-rw, as the cocotb
    # build verilates (see the module docstring): only its UNOPTFLAT is taken, since
    # public signals also hide UNUSED* warnings that pass 1 reports.
    for cmd, only in ((base, None), ([*base[:2], "--public-flat-rw", *base[2:]],
                                     PUBLIC_ONLY)):
        proc = launch.verilator(cmd, exe=exe, timeout=120, cwd=f.parent)
        if not proc.ran:
            notes.append(f"S11: verilator failed to run on {f.name}: {proc.why()}")
            break
        text = proc.stdout + proc.stderr
        hits = 0
        for m in VERILATOR_MSG.finditer(text):
            kind, code, file, line, msg = m.groups()
            if only is not None and code not in only:
                continue
            path = Path(file) if Path(file).is_absolute() else (f.parent / file)
            label = f"Verilator {code or kind.lower()}: {msg.strip()}"
            if only is not None:
                label += (" (in the simulation build, which verilates with "
                          "--public-flat-rw; give each level of the logic its own signal)")
            k = (str(path.resolve()), int(line), label)
            findings.setdefault(k, k)
            hits += 1
        if only is None and proc.returncode != 0 and hits == 0:
            first = next((ln for ln in text.splitlines() if ln.startswith("%Error")),
                         None)
            if first is None:  # no Verilator diagnostic: the tool failed, not the file
                notes.append(f"S11: verilator failed on {f.name} without a diagnostic "
                             f"(exit {proc.returncode}): {' '.join(text.split())[:200]}")
                break
            findings.setdefault((str(f), 1, first), (str(f), 1, f"Verilator: {first}"))
        if only is None and proc.returncode != 0:
            break  # pass 1 already failed: the second pass adds nothing readable
    if not proc.ran:  # a launch failure is not kept: the next run tries again
        raise _NoCache((list(findings.values()), notes))
    return list(findings.values()), notes


def verible_status() -> dict:
    """``{"ok", "path", "version", "message"}`` for verible-verilog-format: ``ok`` False when
    it is absent or older than ``VERIBLE_MIN`` (``message`` says which, and that the S11
    format check is skipped). Used by lint and by ``asp check``."""
    exe = find("verible_format", "verible-verilog-format")
    if not exe:
        return {"ok": False, "path": None, "version": None,
                "message": "S11: verible-verilog-format not found (site config `verible_format`, "
                           "PATH); format check skipped"}
    proc = launch.tool("verible_format", ["--version"], exe=exe, timeout=20)
    if not proc.ran:
        return {"ok": False, "path": exe, "version": None,
                "message": f"S11: verible-verilog-format at {exe} does not run ({exe}: "
                           f"{proc.why()}); format check skipped"}
    text = proc.stdout + proc.stderr
    build = _VERIBLE_BUILD.search(text)
    date = _VERIBLE_DATE.search(text)
    parts = ([f"v0.0-{build.group(1)}"] if build else []) + (
        [f"commit {date.group(1)}"] if date else [])
    shown = " ".join(parts)
    old = (int(build.group(1)) < VERIBLE_MIN[0]) if build else (
        date.group(1) < VERIBLE_MIN[1] if date else False)
    if old:
        return {"ok": False, "path": exe, "version": shown,
                "message": f"S11: verible-verilog-format {shown} at {exe} is older than "
                           f"the minimum v0.0-{VERIBLE_MIN[0]} (commit {VERIBLE_MIN[1]}; "
                           "docs/INSTALL.md); its output differs, so the format check is "
                           "skipped"}
    return {"ok": True, "path": exe, "version": shown or "unknown", "message": ""}


def verible_format(files: list[Path]) -> tuple[list[tuple[Path, int, str]], list[str], str | None]:
    status = verible_status()
    if not status["ok"]:
        return [], [status["message"]], None
    exe = status["path"]
    findings: list[tuple[Path, int, str]] = []
    notes: list[str] = []

    def one(f: Path) -> tuple[list[Any], list[str]]:
        key = cache_key("verible", files=[f], tool=exe)
        return cached("verible", key, lambda: _verible_one(f, exe))

    for found, file_notes in pmap(one, files):
        findings += [(Path(p), int(line), msg) for p, line, msg in found]
        notes += file_notes
    return findings, notes, exe


def _verible_one(f: Path, exe: str) -> tuple[list[Any], list[str]]:
    proc = launch.tool("verible_format", [str(f)], exe=exe, timeout=60)
    if not proc.ran:
        raise _NoCache(([], [f"S11: verible-verilog-format failed on {f.name}: "
                             f"{proc.why()}"]))
    if "syntax error" in proc.stderr or proc.returncode != 0:
        first = (proc.stderr.strip().splitlines() or ["(no message)"])[0]
        return [], [f"S11: verible-verilog-format cannot parse {f.name}, format not "
                    f"checked ({first})"]
    source = f.read_text(errors="replace")
    complaint = proc.stderr.strip()
    if complaint and proc.stdout == source:
        # verible read the file but could not format it ("Formatted output is lexically
        # different from the input. Please file a bug."): it echoes the input and exits 0,
        # so the comparison below would pass a file nobody formatted.
        first = " ".join(complaint.splitlines()[0].replace(f"{f}:", "").split())
        return [], [f"S11: verible-verilog-format could not format {f}, format not checked "
                    f"(it says: {first[:160]}); a limit of the formatter, not a finding: put "
                    "`// verilog_format: off` and `// verilog_format: on` around the "
                    "construct it cannot format to check the rest of the file"]
    if proc.stdout != source:
        line = _first_difference(source, proc.stdout)
        # The path lint used (site config or PATH), so the fix runs the same formatter.
        return [(str(f), line, f"not in verible-verilog-format style (run {exe} "
                               f"--inplace {f})")], []
    return [], []


def _first_difference(a: str, b: str) -> int:
    for tag, i1, _, _, _ in difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(),
                                                    autojunk=False).get_opcodes():
        if tag != "equal":
            return i1 + 1
    return 1


def verilator_broken(exe: str) -> str | None:
    """Why the Verilator at ``exe`` does not run (``--version`` fails), or None; probed
    once per binary (path and modification time)."""
    try:
        stamp = Path(exe).stat().st_mtime_ns
    except OSError:
        stamp = 0
    return _verilator_broken(exe, stamp)


@functools.cache
def _verilator_broken(exe: str, stamp: int) -> str | None:
    from agentsparse.hwtools._probe import probe

    r = probe("verilator", path=exe)
    return None if r["ok"] else (r.get("error") or "--version failed")


def version(exe: str) -> str:
    """The first two lines of ``<exe> --version`` (memoised on the binary's stamp)."""
    try:
        st = Path(exe).stat()
        stamp = (st.st_size, st.st_mtime_ns)
    except OSError:
        stamp = (0, 0)
    return _version(exe, stamp)


@functools.cache
def _version(exe: str, stamp: tuple[int, int]) -> str:
    proc = launch.run(Path(exe).name, ["--version"], exe=exe, timeout=20)
    if not proc.ran:
        return "unknown"
    lines = [ln.strip() for ln in (proc.stdout + proc.stderr).splitlines() if ln.strip()]
    return " ".join(lines[:2])[:80] if lines else "unknown"
