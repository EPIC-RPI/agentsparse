"""Make, append and load records (docs/contracts/results.md).

Records live one per line in ``results/records.jsonl`` at the study root. ``append`` is
safe for parallel sweep workers: the file is opened in append mode, held under an
exclusive ``flock`` and the whole line goes out in one ``write``.
"""

from __future__ import annotations

import fcntl
import functools
import json
import os
import re
import secrets
import socket
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from agentsparse import __version__
from agentsparse import study as _study

from . import conventions, pkgsrc
from .validate import ESTIMATE_TIERS, RecordError, validate

RECORDS_FILE = Path("results") / "records.jsonl"
# Reports the tools regenerate from the records and sources at the study root (asp dossier,
# asp doc): rewriting one is not a change of what a run measures, so like the records file
# they are left out of the dirty check (otherwise `asp dossier` before a run marked it dirty).
GENERATED_REPORTS = ("dossier.md", "audit.md", "dossier-tradeoff.svg", "dossier.html",
                     "audit.html", "design.html")

# Harness records whose lower tiers ran on a simulated memory model (results.md).
MEMORY_HARNESSES = conventions.MEMORY_HARNESSES
MEMORY_TIERS = conventions.MEMORY_TIERS
MEMORY_PARAM = "memory"

# Units filled in when a caller passes a bare value for a contract metric name. Names whose
# unit is ambiguous (gbps, accuracy, density) are left out on purpose: state the unit.
DEFAULT_UNITS: dict[str, str] = {
    **dict.fromkeys(
        (
            "lut",
            "ff",
            "dsp",
            "bram_tiles",
            "uram",
            "lut_as_memory",
            "cells",
            "cycles",
            "latency_cycles",
            "requests",
            "vectors",
            "mutants_killed",
            "mutants_total",
        ),
        "count",
    ),
    "wns_ns": "ns",
    "wns_ps": "ps",
    "fmax_mhz": "MHz",
    "area_um2": "um2",
    "power_dyn_w": "W",
    "power_leak_w": "W",
    "cycles_per_elem": "cycles/elem",
    "bytes_read": "bytes",
    "beats_per_request": "beats",
    "port_efficiency": "fraction",
    "time_us": "us",
    "bit_exact": "bool",
    "ppl": "1",
    # sizing statistics and the activity coverage of a power record (results.md)
    "acc_bits": "bits",
    "acc_abs_sum_bits": "bits",
    "acc_hwm_bits": "bits",
    "acc_bound_bits": "bits",
    "saturated": "count",
    "activity_coverage": "fraction",
    "inconclusive": "bool",
}


def records_path(src: str | Path) -> Path:
    """The records file for ``src``: a ``.jsonl`` file, or ``<dir>/results/records.jsonl``."""
    src = Path(src)
    return src if src.suffix == ".jsonl" else src / RECORDS_FILE


def _metric(name: str, value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, tuple) and len(value) == 2:
        return {"value": value[0], "unit": value[1]}
    if isinstance(value, bool):
        return {"value": value, "unit": "bool"}
    if name in DEFAULT_UNITS:
        return {"value": value, "unit": DEFAULT_UNITS[name]}
    raise RecordError([f"metrics.{name}: give a unit, as {{'value': v, 'unit': u}} or (v, u)"])


def _git(cwd: Path, *args: str) -> str | None:
    from agentsparse.hwtools import launch

    out = launch.git(["-C", str(cwd), *args], timeout=20)
    return out.stdout if out.returncode == 0 else None


# Files that cannot change what a run measures, left out of the dirty check (results.md,
# "Dirty", amended 2026-11-23): prose (every ``*.md``: brief, contract, decisions,
# walkthrough, verdict, notes), the records and run outputs under ``results/``, the
# generated reports, the agent's own configuration (``.claude/``), the design-browser tour
# and repository housekeeping (the licence and its ``NOTICE``, ``CITATION.cff``,
# ``.gitignore``), and build/ (scratch by study.md, git-ignored or not).
# Everything else in the study (RTL, model, testbenches,
# harness points, study.toml, spec.json, generated headers, scripts) is a source: a
# source that is modified, staged or untracked marks the record dirty.
NOT_SOURCES = ("*.md", "results/", "build/", ".claude/", "tour.toml", "LICENSE", "NOTICE",
               "CITATION.cff", ".gitignore")


#: the exempt FILES at the study root (exact names; a directory of that name holds
#: sources): git's pathspec would exclude a directory's contents too, so these are
#: dropped from git's answer by :func:`only_sources`, not by :func:`_dirty_pathspec`
FILE_EXEMPT = frozenset(n for n in (*NOT_SOURCES, *GENERATED_REPORTS)
                        if not n.startswith("*") and not n.endswith("/"))


def _dirty_pathspec() -> list[str]:
    """What the dirty check asks git for: the study's files under the directory, prose
    (``*.md``) and the exempt directories excepted. The exempt files at the study root
    (:data:`FILE_EXEMPT`) are dropped afterwards (:func:`only_sources`)."""
    out = ["--", "."]
    for name in (*NOT_SOURCES, *GENERATED_REPORTS):
        if name.startswith("*"):
            out.append(f":(exclude,glob)**/{name}")
        elif name.endswith("/"):
            out.append(f":(exclude){name.rstrip('/')}")
    return out


def only_sources(where: str | Path, paths: list[str]) -> list[str]:
    """``paths`` as git prints them for the study at ``where`` (relative to the
    repository root) without the exempt files at the study root (:data:`FILE_EXEMPT`)."""
    prefix = (_git(Path(where), "rev-parse", "--show-prefix") or "").strip()
    out = []
    for p in paths:
        rel = p.strip().strip('"')
        rel = rel[len(prefix):] if prefix and rel.startswith(prefix) else rel
        if rel not in FILE_EXEMPT:
            out.append(p)
    return out


def is_generated(path: str) -> bool:
    """``path`` (relative to the study root) is the records file or a generated report."""
    return path in (RECORDS_FILE.as_posix(), *GENERATED_REPORTS)


def affects_records(path: str) -> bool:
    """Whether a change to ``path`` (relative to the study root) can change what a run
    measures, so that a record made with it modified or untracked is dirty: false for the
    records file, generated reports and everything in :data:`NOT_SOURCES`."""
    p = path.strip().strip('"')
    if is_generated(p) or p.endswith(".md"):
        return False
    return not any(p == n.rstrip("/") or (n.endswith("/") and p.startswith(n))
                   for n in NOT_SOURCES if not n.startswith("*"))


# Headers the flow itself (re)writes from the parameters (asp regress's mirror step):
# a render of model/config.py, which is itself a source. A tracked one modified as the run
# begins is dirty (a hand edit, or a render no commit holds); one the run rewrites while
# it runs, or one never committed, is not an edit anybody made.
RUN_WRITES = ("hw/rtl/gen/", "hw/hls/gen/")


def _run_written(path: str) -> bool:
    p = "/" + path.strip().strip('"')
    return any(f"/{d}" in p for d in RUN_WRITES)


def changed_paths(where: str | Path | None = None) -> list[str] | None:
    """Sources of ``where``'s checkout that differ from its commit (modified, staged,
    deleted or untracked and not git-ignored), by the rule of :func:`source` (paths
    relative to the repository root); ``None`` outside git."""
    cwd = Path(where or Path.cwd())
    # --no-renames: a source moved onto an exempt root name (only_sources) must still
    # show as the deleted source, not as a rename listed under the exempt name only
    status = _git(cwd, "status", "--porcelain", "--no-renames", "--untracked-files=all",
                  *_dirty_pathspec())
    if status is None:
        return None
    # an untracked header the flow writes (RUN_WRITES) is a render of the parameters,
    # not an edit: before its first commit it does not dirty anything
    return only_sources(cwd, [line[3:].strip() for line in status.splitlines() if line.strip()
                              and not (line.startswith("??") and _run_written(line[3:]))])


def sources_differ(where: str | Path, old: str, new: str) -> bool | None:
    """Whether a source (not prose: :func:`changed_paths`' rule) differs between commits
    ``old`` and ``new`` of ``where``'s repository; ``None`` when git cannot tell."""
    out = _git(Path(where), "diff", "--name-only", "--no-renames", f"{old}..{new}",
               *_dirty_pathspec())  # --no-renames: see changed_paths
    if out is None:
        return None
    return bool(only_sources(where, [x for x in out.splitlines() if x.strip()]))


@functools.lru_cache(maxsize=1)
def package_version() -> str:
    """``__version__`` plus the framework checkout's short git hash when available, as a
    local version part: ``0.2.0.dev0+1a2b3c4``. When tracked files of the installed
    package differ from that commit, ``.dirty`` follows the hash (``+1a2b3c4.dirty``):
    the code that made the record is then held by no commit. Outside git, or with a
    version that already has a local part, the plain ``__version__``. Readers compare
    the version part only (``dossier.tradeoff.package_release``)."""
    pkg_dir = Path(__file__).resolve().parent.parent
    sha = _git(pkg_dir, "rev-parse", "--short", "HEAD")
    sha = sha.strip() if sha else ""
    if not sha or "+" in __version__:
        return __version__
    status = _git(pkg_dir, "status", "--porcelain", "--untracked-files=no", "--", ".")
    dirty = status is None or bool(status.strip())
    return f"{__version__}+{sha}{'.dirty' if dirty else ''}"


PIN_MODES = ("refuse", "warn")
_PIN_WARNED: set[tuple[str, str]] = set()


def pin_mode(st: _study.Study | None) -> str:
    """``[study] framework_pin``: ``refuse`` (the default: a record off the pin is
    refused) or ``warn`` (it is written, with ``tools.framework_pin`` and
    ``tools.framework_off_pin`` naming the pin and the framework it ran on, and a warning;
    a campaign whose framework moves under it keeps its records, a card run its import)."""
    raw = str(((st.raw.get("study") or {}).get("framework_pin") or "refuse") if st
              else "refuse").strip().lower()
    return raw if raw in PIN_MODES else "refuse"


def ran_on(rec: dict[str, Any]) -> str:
    """The framework a record's measurement ran on: ``tools.framework_ran`` when an
    import knows it (the document names the framework of the run), else
    ``source.package`` (the framework that wrote the record)."""
    return str((rec.get("tools") or {}).get("framework_ran")
               or (rec.get("source") or {}).get("package") or "")


def framework_pin(st: _study.Study | None, package: str | None = None) -> str:
    """Why a record of study ``st`` may not be written on this framework: ``[study]
    framework = "<commit>"`` pins a measurement campaign (study.md, "Framework") and the
    installed framework (``package``, default :func:`package_version`) is another commit
    or a modified checkout. ``""`` when nothing is pinned or the pin holds."""
    pin = str(((st.raw.get("study") or {}).get("framework") or "") if st else "").strip()
    if not pin:
        return ""
    package = package or package_version()
    local = package.partition("+")[2]
    commit, _, flag = local.partition(".")
    if commit and (commit.startswith(pin) or pin.startswith(commit)) and flag != "dirty":
        return ""
    if pin_mode(st) == "warn":
        return (f"study.toml [study] framework = {pin!r} (framework_pin = \"warn\"): the "
                f"framework is {package}, not the pinned commit; records are written with "
                "tools.framework_off_pin naming it")
    return (f"study.toml [study] framework = {pin!r} pins this study's records to that "
            f"framework commit; the installed agentsparse is {package}. Run a checkout of "
            f"it (git -C <agentsparse checkout> worktree add <dir> {pin}; PYTHONPATH=<dir>), "
            "change the pin with a decisions.md entry, set [study] framework_pin = \"warn\" "
            "to keep records off the pin (marked), or run with --no-record")


def source(where: str | Path | None = None) -> dict[str, Any]:
    """Provenance of ``where`` (default: the working directory): short commit, whether a
    source differs from it, and the package version (with framework git hash when run
    from a checkout). Outside git: commit and dirty are ``None``. A *source* is any file
    of the study but prose, run outputs, generated reports and housekeeping
    (:data:`NOT_SOURCES`, ``GENERATED_REPORTS``); an untracked source counts. A run that
    registered its start (:func:`start_run`) gets :func:`during` of that start instead.
    ``package_sources``: the package HDL files this process handed to a tool so far, with
    their digests (:mod:`agentsparse.results.pkgsrc`), when there are any."""
    cwd = Path(where or Path.cwd())
    commit = _git(cwd, "rev-parse", "--short", "HEAD")
    changed = changed_paths(cwd) if commit is not None else None
    out: dict[str, Any] = {
        "commit": commit.strip() if commit else None,
        "dirty": None if changed is None else bool(changed),
        "package": package_version(),
    }
    used = pkgsrc.used()
    if used:  # the package HDL this process handed to a tool so far (results.pkgsrc)
        out["package_sources"] = used
    return out


# The source of each study root as the run in this process began (start_run).
_RUN_START: dict[Path, dict[str, Any]] = {}


def start_run(where: str | Path | None = None, *, fresh: bool = False) -> dict[str, Any] | None:
    """Take the source of ``where``'s study as this process's run begins (once per study
    root and process, or again with ``fresh``: the ``asp`` entry point calls it so for
    each command). Records ``record()`` builds for that study afterwards carry
    :func:`during` of this start. ``None`` outside a study."""
    try:
        root = _study.find_root(where or Path.cwd()).resolve()
    except _study.StudyError:
        return None
    if fresh or root not in _RUN_START:
        _RUN_START[root] = source(root)
    return _RUN_START[root]


def run_start(root: str | Path) -> dict[str, Any] | None:
    """The start registered for the study at ``root`` (:func:`start_run`), if any."""
    return _RUN_START.get(Path(root).resolve())


def during(start: dict[str, Any] | None, now: dict[str, Any],
           where: str | Path | None = None) -> dict[str, Any]:
    """The ``source`` of a record measured by a run that began at ``start`` and records
    at ``now`` (results.md, "Dirty"): the commit the run began from, dirty when a source
    was modified or untracked when the run began, is so now (edited during the run, so
    the run may have read it), or differs between the start commit and the commit now (a
    source edited and committed during the run). Prose edited or committed during the run
    changes nothing, and neither do the headers the flow writes during the run
    (:data:`RUN_WRITES`; checked at the start like every source). Without ``where`` a
    moved commit counts as dirty (it cannot be told what the move changed)."""
    if not start or start.get("commit") is None:
        return now
    moved = now.get("commit") != start.get("commit")
    dirty_now = now.get("dirty")
    if where is not None:
        if moved and now.get("commit"):
            differ = sources_differ(where, start["commit"], now["commit"])
            moved = True if differ is None else differ
        if dirty_now:  # what the run itself wrote (RUN_WRITES) is no edit made during it
            changed = changed_paths(where)
            dirty_now = changed is None or any(not _run_written(p) for p in changed)
    return {**now, "commit": start["commit"],
            "dirty": bool(start.get("dirty") or dirty_now or moved)}


def dirty_warning(where: str | Path | None, start: dict[str, Any] | None = None) -> str:
    """A loud one-paragraph warning when records made now at ``where`` would carry
    ``source.dirty: true`` (``start``: the run's source when it began), else ``""``."""
    now = source(where)
    src = during(start, now, where)
    if not src.get("dirty"):
        return ""
    files = changed_paths(where) or []
    what = (f"uncommitted or untracked sources ({len(files)} file(s)): "
            + ", ".join(files[:5]) + (" ..." if len(files) > 5 else "")) if files else \
        "the tree changed while the run was going (edited, committed or checked out)"
    return (f"WARNING: {what}; records from this run carry source.dirty=true and no commit "
            "holds what they measured. Commit, then record; while iterating pass "
            "--no-record.")


def _source_for(where: str | Path | None) -> dict[str, Any]:
    """``source(where)``, from the start of the run when one was registered there."""
    now = source(where)
    start = run_start(where) if where is not None else None
    return during(start, now, where) if start else now


def _enclosing_study(where: str | Path | None) -> _study.Study | None:
    """The study at or above ``where``, or ``None`` when there is none. A study.toml that
    exists but is invalid still raises."""
    if where is None:
        return None
    try:
        root = _study.find_root(where)
    except _study.StudyError:
        return None
    return _study.load(root)


def _new_id(now: datetime, taken: set[str] | frozenset[str] = frozenset()) -> str:
    """A new id: this second's timestamp and six random hex digits, drawn again while it
    is one this process minted already or one of ``taken`` (ids of the file being
    appended to). Before 2026-11-27 a draw was not checked: 320 records minted in one or
    two seconds shared an id about once in 300 runs."""
    while True:
        rid = f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"
        if rid not in _MINTED and rid not in taken:
            _MINTED.add(rid)
            return rid


# Ids this process minted (results.record) and has not appended yet. Append looks every id
# up in the file (its id index, kept incrementally): an id minted here that another process
# wrote meanwhile (the same second, the same draw) is minted again before the write, so two
# records never share an id; any other id already in the file is refused.
_MINTED: set[str] = set()


# -- what a record says about the machine that made it (results.md, "Host paths") -------

# An absolute path in free text: not inside a word, a relative path or a ``~`` path; after
# ``:`` too (``PATH=/a:/b``, ``host:/path``), but never a URL's ``//``.
_ABS_PATH = re.compile(r"(?<![\w/.~-])(/(?!/)[^\s`'\"()\[\]{}<>|,;:]+)")
# A file URL's path (``file:///data/<login>/x``), which _ABS_PATH leaves to URLs.
_FILE_URL = re.compile(r"(file://)(/[^\s`'\"()\[\]{}<>|,;:]+)")
USER_MARK = "<user>"
HOST_MARK = "<host>"


@functools.lru_cache(maxsize=1)
def _login() -> str:
    try:
        import getpass

        return getpass.getuser()
    except (KeyError, OSError, ImportError):
        return ""


@functools.lru_cache(maxsize=1)
def _host_lookup() -> tuple[tuple[str, ...], str]:
    """``(names, domain)``, read once per process: :func:`host_names` and the DNS domain
    of the fully qualified name (``lab.example.org`` of ``<host>.lab.example.org``), or
    ``""`` when the name has fewer than three labels."""
    out: list[str] = []
    fqdn = ""
    for get in (socket.getfqdn, socket.gethostname):
        try:
            name = get()
        except OSError:
            continue
        if name.count(".") > fqdn.count("."):
            fqdn = name
        for n in (name, (name or "").split(".")[0]):
            if n and len(n) >= 2 and not n.startswith("localhost") and n not in out:
                out.append(n)
    # the domain names the site only when it has three labels or more (ecse.example.edu),
    # not a public two-label domain (example.org) that other sites' hosts share
    domain = fqdn.split(".", 1)[1] if fqdn.count(".") >= 3 else ""
    return tuple(sorted(out, key=len, reverse=True)), domain


def host_names() -> list[str]:
    """This machine's host names as a record must not carry them: the fully qualified
    name, the one ``gethostname`` gives and its first label (``<host>.lab.example.org`` and
    ``<host>``), longest first; ``localhost`` and names shorter than three characters are
    left alone. Read once per process."""
    return [n for n in _host_lookup()[0] if len(n) >= 3]


def _word_like(name: str) -> bool:
    """A bare host label that could be an ordinary word (``sim``, ``lab``): letters only,
    or shorter than three characters. Such a label is replaced only in host position."""
    return "." not in name and (name.isalpha() or len(name) < 3)


@functools.lru_cache(maxsize=1)
def _host_patterns() -> tuple[re.Pattern[str], ...]:
    names, domain = _host_lookup()
    pats = []
    if domain:  # any host of this machine's domain: <other>.lab.example.org too
        pats.append(re.compile(rf"(?<![A-Za-z0-9.-])[A-Za-z0-9-]+\.{re.escape(domain)}"
                               r"(?![A-Za-z0-9-])"))
    for n in names:
        e = re.escape(n)
        if _word_like(n):  # only as a host: after @, or before :/ (host:/path)
            pats.append(re.compile(rf"(?<=@){e}(?![A-Za-z0-9.-])"))
            pats.append(re.compile(rf"(?<![\w./@-]){e}(?=:/)"))
        else:
            pats.append(re.compile(rf"(?<![A-Za-z0-9]){e}(?![A-Za-z0-9])"))
    return tuple(pats)


def without_host_names(text: str) -> str:
    """``text`` with this machine's host names, and any name in its domain, as
    ``<host>``."""
    for pat in _host_patterns():
        text = pat.sub(HOST_MARK, text)
    return text


class _Neutral:
    """What :func:`neutral_path` and :func:`neutral_text` need, worked out once: the study
    root and its build directory as prefixes, the home directory as written and as
    resolved (a symlinked home), and the login."""

    def __init__(self, root: Path | None) -> None:
        self.roots: list[tuple[str, str]] = []
        if root is not None:
            pairs = {str(Path(root)): ".", str(Path(root).resolve()): "."}
            try:
                b = _study.build_root(root)
                if b.resolve() != Path(root).resolve() / "build":
                    pairs.update({str(b): "build", str(b.resolve()): "build"})
            except (OSError, ValueError):
                pass
            self.roots = sorted(pairs.items(), key=lambda kv: len(kv[0]), reverse=True)
        home = Path.home()
        self.homes = sorted({h for h in (str(home), str(home.resolve())) if h not in ("", "/")},
                            key=len, reverse=True)
        user = re.escape(_login())
        if len(_login()) >= 3:  # in a path wherever no letter is beside it
            self.user: re.Pattern[str] | None = re.compile(
                rf"(?<![A-Za-z]){user}(?![A-Za-z])")
        elif user:  # a short login is matched in a user position only
            self.user = re.compile(rf"(?:(?<=^/home/)|(?<=^/Users/)|(?<=^/data/)|(?<=/home/)"
                                   rf"|(?<=/data/)|(?<=pytest-of-)){user}(?![A-Za-z0-9])")
        else:
            self.user = None
        # user@host in free text, any length of login
        self.at = re.compile(rf"(?<![\w.-]){user}(?=@)") if user else None

    def path(self, path: str) -> str:
        if not path.startswith("/"):
            return path
        body, sep, rest = path.partition("::")  # a test node id after the file
        rest = _ABS_PATH.sub(lambda m: self.path(m.group(1)), rest) if sep else rest
        for prefix, rep in self.roots:
            if body == prefix:
                return rep + sep + rest
            if body.startswith(prefix + "/"):
                tail = body[len(prefix) + 1:]
                return (tail if rep == "." else f"{rep}/{tail}") + sep + rest
        for home in self.homes:
            if body == home or body.startswith(home + "/"):
                body = "~" + body[len(home):]
                break
        if self.user is not None:
            body = self.user.sub(USER_MARK, body)
        return body + sep + rest

    def text(self, text: str) -> str:
        out = _FILE_URL.sub(lambda m: m.group(1) + self.path(m.group(2)), text)
        out = _ABS_PATH.sub(lambda m: self.path(m.group(1)), out)
        if self.at is not None:
            out = self.at.sub(USER_MARK, out)
        return without_host_names(out)


def neutral_path(path: str, root: Path | None = None) -> str:
    """One absolute path as a record stores it (results.md, "Host paths"): inside the
    study root relative to it (the root itself ``.``); under the study's build directory
    elsewhere ``build/<path below it>``; under the home directory (as written or resolved)
    ``~/...``; anywhere else the same path with the login name, where no letter is beside
    it, as ``<user>`` (``/data/<user>/runs/x.json``, ``/tmp/pytest-of-<user>/...``). On the
    machine that made the record :func:`local_path` finds the file again; elsewhere the
    path says which file, not whose disk. Any other string is returned as it is. POSIX
    paths only."""
    return _Neutral(root).path(path)


def local_path(art: str, root: Path | None = None) -> Path:
    """The file an artifact names, on the machine that made the record: the inverse of
    :func:`neutral_path` (study-relative against ``root``, ``build/`` under the study's
    build directory wherever it is, ``~`` expanded, ``<user>`` the login)."""
    body = art.split("::", 1)[0]
    if body.startswith("~"):
        return Path(body).expanduser()
    if body.startswith("/"):
        return Path(body.replace(USER_MARK, _login()))
    if root is None:
        return Path(body)
    if body == "build" or body.startswith("build/"):
        return _study.build_root(root) / body[len("build/"):]
    return Path(root) / body


def neutral_text(text: str, root: Path | None = None) -> str:
    """``text`` (a note, a tool's version line) with every absolute path in it as
    :func:`neutral_path` writes it, including one after ``:`` (``PATH=/a:/b``,
    ``host:/path``), and this machine's host names and its domain's as ``<host>``."""
    return _Neutral(root).text(text)


def record(
    study_dir: str | Path | None,
    *,
    link: str,
    tier: str,
    metrics: dict[str, Any],
    tools: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    variant: str | None = None,
    role: str = "candidate",
    estimated: bool | None = None,
    ok: bool = True,
    workload: str | None = None,
    artifacts: list[str] | None = None,
    note: str | None = None,
    study: str | None = None,
    visibility: str | None = None,
    unit: str | None = None,
    harness: str | None = None,
) -> dict[str, Any]:
    """Build and validate one record.

    ``study``, ``visibility``, ``unit`` (study top) and ``harness`` come from the
    ``study.toml`` at or above ``study_dir``. With no study (``study_dir`` is ``None`` or
    has no study.toml) they must be passed explicitly; ``harness`` then defaults to
    ``"none"``. An explicit ``visibility`` that contradicts the study is an error.
    ``estimated`` defaults to true exactly for the ``model`` and ``projection`` tiers and the
    ``projection`` link. A metric may be ``{"value", "unit"}``, ``(value, unit)``, a bool, or
    a bare number for a contract metric name with an unambiguous unit (``DEFAULT_UNITS``).
    """
    st = _enclosing_study(study_dir)
    if st is not None:
        if visibility is not None and visibility != st.visibility:
            raise RecordError(
                [f"visibility {visibility!r} contradicts study.toml ({st.visibility!r})"]
            )
        study = study or st.name
        visibility = st.visibility
        unit = unit or st.top
        harness = harness or str(st.harness.get("name", "none"))
    harness = harness or "none"
    neutral = _Neutral(st.root if st is not None else None)  # once per record
    if estimated is None:
        estimated = tier in ESTIMATE_TIERS or link == "projection"
    now = datetime.now().astimezone()
    rec: dict[str, Any] = {
        "schema": 1,
        "id": _new_id(now),
        "ts": now.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "study": study,
        "visibility": visibility,
        "unit": unit,
    }
    if variant is not None:
        rec["variant"] = variant
    rec.update(role=role, params=dict(params or {}), harness=harness)
    if workload is not None:
        rec["workload"] = workload
    rec.update(
        link=link,
        tier=tier,
        estimated=estimated,
        ok=ok,
        metrics={k: _metric(k, v) for k, v in metrics.items()},
        tools={k: neutral.text(v) if isinstance(v, str) else v
               for k, v in (tools or {}).items()},
        source=_source_for(st.root if st else study_dir),
    )
    if artifacts is not None:
        rec["artifacts"] = [neutral.text(neutral.path(str(a))) for a in artifacts]
    if note is not None:
        rec["note"] = neutral.text(note)
    # Drop None so a missing explicit field reads as "is required", not a type error.
    rec = {k: v for k, v in rec.items() if v is not None}
    return validate(rec)


def is_bookkeeping(rec: dict[str, Any]) -> bool:
    """A retraction, supersession or migration record: about other records, never a
    measurement (a framework pin does not refuse it)."""
    return any(str(a).startswith(("retracts:", "migrates:")) for a in rec.get("artifacts") or [])


def check(target: str | Path, rec: dict[str, Any]) -> Path:
    """Every check :func:`append` makes on ``rec`` before it writes (schema, conventions,
    framework pin, visibility), without writing; the records file of ``target``. A dry run
    calls it so it refuses what the real run refuses. With ``framework_pin = "warn"`` the
    marking keys are added to ``rec`` as :func:`append` adds them."""
    validate(rec)
    from .card_identity import cutoff_problems  # card runs since the cutoff (card_identity)

    broken = conventions.problems(rec) + cutoff_problems(rec)
    if broken:
        raise RecordError(broken, f"record {rec.get('id')}")
    path = records_path(target)
    why = interrupted(path) or writable(path)
    if why:
        raise RecordError([why], str(path))
    st = _enclosing_study(path.parent)
    ran = ran_on(rec)
    pinned = framework_pin(st, ran or None)
    end = str((rec.get("tools") or {}).get("framework_ran_at_end") or "")
    if not pinned and end:  # the framework moved during the run it imports
        pinned, ran = framework_pin(st, end), end
    if pinned and not is_bookkeeping(rec):
        if pin_mode(st) != "warn":
            raise RecordError([pinned], str(path))
        pin = str((st.raw.get("study") or {}).get("framework")) if st else ""
        rec.setdefault("tools", {}).update(framework_pin=pin, framework_off_pin=ran)
        validate(rec)
        if (str(path), ran) not in _PIN_WARNED:  # once per records file and framework
            _PIN_WARNED.add((str(path), ran))
            print(f"[asp] WARNING: {pinned}", file=sys.stderr)
    if st is not None and rec["visibility"] != st.visibility:
        raise RecordError(
            [f"a {rec['visibility']} record cannot go into {st.visibility} study {st.name!r}"],
            str(path),
        )
    return path


def append(target: str | Path, rec: dict[str, Any]) -> Path:
    """Validate ``rec`` and append it as one line to the records file of ``target`` (a study
    directory or a ``.jsonl`` path). Refuses a record whose visibility differs from the
    enclosing study's, that breaks a record convention (bands, sizing metrics, spot
    tools, power activity, or memory preset: :mod:`agentsparse.results.conventions`,
    results.md), or whose id the file already holds. Returns the file written.

    The write holds the file's ``flock`` (:func:`locked`): after a torn last line (a write
    cut short by a crash or a full disk) the record goes on a line of its own, never glued
    onto the fragment."""
    return append_all(target, [rec])


def append_all(target: str | Path, recs: list[dict[str, Any]], *,
               keep: Any = None) -> Path:
    """Append every record of ``recs`` (each checked as :func:`append` checks it) in ONE
    write under ONE hold of the lock: all of them or none (a check that fails writes
    nothing; a write cut short, by a full disk say, is truncated back to the file's size
    before it and the error raised). ``keep`` (optional): called under the lock with the
    records file's current rows (raw, as :func:`load` with ``check=False`` reads them) and
    the list, it returns the records to write after all (a bulk retraction drops those
    another process retracted meanwhile). An id already in the file, or twice in ``recs``,
    is refused (results.md, "Retractions": a record is never appended again). An id this
    process minted that the file already holds (another process, the same second, the same
    draw) is minted again before the write, **in the caller's record** (``rec["id"]`` is
    replaced in place), so whatever the caller prints or cites after the append is the id
    written; a caller reads an id after the append, not before. Returns the file
    written."""
    path = records_path(target)
    for rec in recs:
        check(path, rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path) as fd:
        _refuse_interrupted(path)  # a rewrite killed while this waited for the lock
        known: set[str] | None = None
        if keep is not None:
            now = load(path, check=False)
            recs = list(keep(now, recs))
            known = {str(r.get("id")) for r in now if isinstance(r, dict)}
        if not recs:
            return path
        ids = [str(r.get("id")) for r in recs]
        twice = sorted({i for i in ids if ids.count(i) > 1}) if len(ids) != len(set(ids)) \
            else []
        if known is None:
            known = _ids(fd)  # the id index (incremental: only new lines are read)
        for rec in recs:  # an id minted here that the file holds now: minted again
            rid = str(rec.get("id"))
            if rid in _MINTED and rid in known:
                _MINTED.discard(rid)
                rec["id"] = _new_id(_id_time(rid), known | set(ids))
        ids = [str(r.get("id")) for r in recs]
        taken = twice + [i for i in dict.fromkeys(ids) if i in known]
        if taken:
            raise RecordError([f"id {i} is already a record of this file (a record is "
                               "appended once; a retraction is final: re-run the "
                               "measurement for a new record)" for i in taken], str(path))
        # allow_nan=False: validate refuses NaN already; never write a line that is not JSON
        data = "".join(json.dumps(r, separators=(",", ":"), sort_keys=False, allow_nan=False)
                       + "\n" for r in recs).encode()
        size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b"\n":
            data = b"\n" + data  # a torn last line stays a line of its own (reported by load)
        view = memoryview(data)
        try:
            while view:  # a regular-file write is whole in practice; a short one is not kept
                view = view[os.write(fd, view) :]
        except OSError:
            os.ftruncate(fd, size)  # all or nothing: never a torn line of our own
            raise
        _MINTED.difference_update(ids)  # appended: a second append of one is looked up
        _advance(fd, size, data, ids)
    return path


def _advance(fd: int, size: int, data: bytes, ids: list[str]) -> None:
    """Extend this process's id index (:func:`_ids`) by the lines just written at ``size``,
    so it stays at the end of the file and an edit of the file that does not grow it is
    seen as one; dropped when it did not end where the write began."""
    st = os.fstat(fd)
    key = (st.st_dev, st.st_ino)
    ix = _ID_INDEX.get(key)
    if ix is None:
        return
    if ix["offset"] != size or data.startswith(b"\n") or st.st_size != size + len(data):
        del _ID_INDEX[key]
        return
    ix["offset"] += len(data)
    ix["ids"].update(ids)
    ix["tail"] = (ix["tail"] + data)[-min(_EDGE, ix["offset"]):]
    if len(ix["head"]) < _EDGE:
        ix["head"] = os.pread(fd, min(_EDGE, ix["offset"]), 0)
    ix["mtime"] = st.st_mtime_ns


class locked:
    """``with locked(path) as fd``: ``path`` open for appending (created when missing),
    held under the exclusive ``flock`` every writer of a records file takes. A file
    replaced while this waited for the lock (no writer of the package replaces it; a git
    checkout or a hand ``mv`` can) is opened again, so nothing is written into the
    replaced file. A file this process may not write is a ``RecordError``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.fd = -1

    def __enter__(self) -> int:
        for _ in range(100):
            try:
                fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
            except PermissionError as exc:
                raise RecordError([_unwritable(self.path)], str(self.path)) from exc
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                now = os.stat(self.path)
            except OSError:
                os.close(fd)
                continue
            held = os.fstat(fd)
            if (now.st_dev, now.st_ino) == (held.st_dev, held.st_ino):
                self.fd = fd
                return fd
            os.close(fd)  # replaced while waiting: open the new file
        raise RecordError(["the records file kept being replaced; nothing written"],
                          str(self.path))

    def __exit__(self, *exc: Any) -> None:
        os.close(self.fd)  # closing releases the lock


def _unwritable(path: Path) -> str:
    return (f"this process may not write {'the records file' if path.exists() else 'into'} "
            f"{path if path.exists() else path.parent} (permission denied); nothing written")


def writable(path: Path) -> str:
    """Why a records file cannot be written by this process, ``""`` when it can (the
    real run's ``open`` fails there; a dry run says so too)."""
    path = Path(path)
    if path.exists():
        return "" if os.access(path, os.W_OK) else _unwritable(path)
    parent = next((p for p in path.parents if p.exists()), None)
    return "" if parent is None or os.access(parent, os.W_OK | os.X_OK) else _unwritable(path)


#: beside a records file while it is rewritten in place (``<name>.rewriting``): names the
#: flushed copy of the whole file, its size and sha256, and the files the rewrite made
REWRITING = ".rewriting"


def marker_path(path: Path) -> Path:
    return Path(path).with_name(Path(path).name + REWRITING)


def interrupted(path: str | Path) -> str:
    """Why the records file ``path`` may not be read or written: a rewrite in place
    (migration, repair) was interrupted, so the file may be empty, short or torn while
    the marker names the copy of the whole file. ``""`` when there is no marker."""
    path = records_path(path)
    m = marker_path(path)
    if not m.exists():
        return ""
    try:
        copy = path.parent / json.loads(m.read_text())["copy"]
    except (OSError, ValueError, KeyError, TypeError):
        copy = Path("<the copy the marker names>")
    return (f"an interrupted rewrite: restore {copy} over {path} (cp), then remove {m}; "
            "`asp results repair --restore` does both after checking the copy's size and "
            "sha256 (results.md, \"Torn lines\")")


def _refuse_interrupted(path: Path) -> None:
    why = interrupted(path)
    if why:
        raise RecordError([why], str(path))


def _fsync_dir(d: Path) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _line_ids(data: bytes) -> set[str]:
    out = set()
    for line in data.split(b"\n"):
        try:
            row = json.loads(line) if line.strip() else None
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            out.add(row["id"])
    return out


def rewrite(fd: int, data: bytes, copy: Path, path: Path, *, made: tuple[Path, ...] = (),
            command: str = "") -> None:
    """Rewrite the records file ``path`` open at ``fd`` (held under :class:`locked`) IN
    PLACE with ``data``: truncated and written through the same inode, then flushed to
    disk, so a writer waiting for the lock, whatever framework it runs (an older one opens
    the path once and never looks again), appends after the new lines rather than into a
    replaced file. ``copy``: the full copy of the file already written and flushed beside
    it (the migration's preserved original, repair's copy). Before the truncate a marker
    (:func:`marker_path`) is written and flushed with its directory, naming the copy, its
    size and sha256, the size and sha256 of ``data`` and the ids ``data`` adds, ``made``
    (the files the operation made, removed by a restore) and ``command`` (what to run
    again after a restore); it is removed only after the rewritten file is flushed. While
    it exists every reader and writer refuses (:func:`interrupted`), so a kill inside the
    rewrite never leaves a short file that reads as valid; :func:`restore` puts the copy
    back."""
    import hashlib

    m = marker_path(path)
    body = copy.read_bytes()
    info = {"file": path.name, "copy": copy.name, "size": len(body),
            "sha256": hashlib.sha256(body).hexdigest(), "data_size": len(data),
            "data_sha256": hashlib.sha256(data).hexdigest(),
            "data_new_ids": sorted(_line_ids(data) - _line_ids(body)),
            "made": [p.name for p in made], "command": command}
    mfd = os.open(m, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        _write_all(mfd, (json.dumps(info) + "\n").encode())
        os.fsync(mfd)
    finally:
        os.close(mfd)
    _fsync_dir(path.parent)
    _ID_INDEX.clear()
    try:
        os.ftruncate(fd, 0)
        _write_all(fd, data)
        os.fsync(fd)
    except OSError as exc:
        raise RecordError([f"rewriting the file failed ({exc}); {interrupted(path)}"]) from exc
    m.unlink()
    _fsync_dir(path.parent)


def _appended_meanwhile(damaged: bytes, known: set[str]) -> tuple[list[bytes], list[bytes]]:
    """The records an older-framework writer (which knows no marker) appended to the file
    after the interruption: every complete line of ``damaged`` that is a valid record whose
    id is not in ``known`` (the copy's and the rewrite's own), also when glued onto a torn
    line before it; and the fragments left over (an unterminated last line, or a complete
    line that holds no such record and is not the rewrite's own)."""
    from .validate import problems

    keep: list[bytes] = []
    rest: list[bytes] = []
    lines = damaged.split(b"\n")
    tail = lines.pop()  # after the last newline: b"" or an unterminated fragment
    for line in lines:
        if not line.strip():
            continue
        found = None
        for at in [0] + [i for i in range(1, len(line)) if line.startswith(b'{"schema"', i)]:
            try:
                row = json.loads(line[at:])
            except ValueError:
                continue
            if isinstance(row, dict) and not problems(row):
                found = (at, row)
                break
        if found is None:
            rest.append(line)
            continue
        at, row = found
        if at:
            rest.append(line[:at])  # the torn line it was glued onto
        if row["id"] not in known:
            keep.append(line[at:])
    if tail.strip():
        rest.append(tail)
    return keep, rest


def restore(path: Path) -> str:
    """Undo an interrupted rewrite (:func:`rewrite`): under the lock, check the copy the
    marker names against its size and sha256, write it back over the records file in
    place and after it every record an older-framework writer appended meanwhile
    (:func:`_appended_meanwhile`), flush, put any fragment left over in a side file,
    remove the files the interrupted operation made and the marker. Returns what it did
    and what to run again; raises ``RecordError`` when there is no marker or the copy does
    not match."""
    import hashlib
    from datetime import datetime

    path = records_path(path)
    m = marker_path(path)
    if not m.exists():
        raise RecordError(["no interrupted rewrite (no marker beside the file); nothing to "
                           "restore"], str(path))
    info = json.loads(m.read_text())
    copy = path.parent / info["copy"]
    body = copy.read_bytes() if copy.is_file() else None
    if body is None or len(body) != info["size"] or \
            hashlib.sha256(body).hexdigest() != info["sha256"]:
        raise RecordError([
            f"{copy}: missing, or not the size and sha256 the marker {m} names; nothing "
            f"restored. Ways out: take {path.name} from the study's git history (`git log "
            f"-- {path.parent.name}/{path.name}`, `git show <commit>:<path> > <file>`) and add "
            "back what was recorded since; or, after reading the file and finding it "
            f"whole, remove {m}"], str(path))
    with locked(path) as fd:
        _ID_INDEX.clear()
        damaged = path.read_bytes()
        known = _line_ids(body) | set(info.get("data_new_ids", []))
        keep, rest = _appended_meanwhile(damaged, known)
        side = None
        if rest:
            side = path.with_name(f"{path.stem}.restore-fragments-"
                                  f"{datetime.now():%Y%m%dT%H%M%S}.txt")
            side.write_bytes(b"".join(x + b"\n" for x in rest))
        os.ftruncate(fd, 0)
        sep = b"" if not keep or not body or body.endswith(b"\n") else b"\n"
        _write_all(fd, body + sep + b"".join(x + b"\n" for x in keep))
        os.fsync(fd)
        for name in info.get("made", []):
            (path.parent / name).unlink(missing_ok=True)
        m.unlink()
        _fsync_dir(path.parent)
    ids = [json.loads(x)["id"] for x in keep]
    command = info.get("command") or "the command that was interrupted (repair, or the migration)"
    return (f"restored {path} from {copy} ({len(body)} bytes, sha256 checked); removed "
            f"{', '.join(info.get('made', [])) or 'nothing else'} and the marker"
            + (f"; kept {len(ids)} record(s) appended during the interruption: "
               f"{', '.join(ids)}" if ids else "")
            + (f"; {len(rest)} fragment(s) of the interrupted write in {side.name}" if side
               else "")
            + f". Now run the interrupted command again ({command})")


# Per process: (device, inode) of a records file -> what of it was read for ids. Extended by
# the bytes appended since (an append-only file only grows); read again from the start when
# the file is shorter, its mtime went back or changed without the file growing, or its
# first or last-read bytes changed (a rewrite). Not caught: a hand edit in place that also
# grows the file and keeps both sampled kilobytes (``validate`` reports a duplicate id).
_ID_INDEX: dict[tuple[int, int], dict[str, Any]] = {}
_EDGE = 1024
_CANON = b'{"schema":1,"id":"'


def _id_time(rid: str) -> datetime:
    """The second an id was minted at (its timestamp part), for minting it again."""
    try:
        return datetime.strptime(rid.split("-", 1)[0], "%Y%m%dT%H%M%S")
    except ValueError:
        return datetime.now()


def _ids(fd: int) -> set[str]:
    """The top-level ids of the records file open at ``fd``: a line's own ``id``, never an
    id another record quotes (a value, a note, an artifact, ``params.id``)."""
    st = os.fstat(fd)
    key = (st.st_dev, st.st_ino)
    ix = _ID_INDEX.get(key)
    if ix is not None and (st.st_size < ix["offset"]
                           or st.st_mtime_ns < ix["mtime"]  # set back: not an append
                           # changed without growing: an edit in place, not an append
                           or (st.st_size == ix["offset"] and st.st_mtime_ns != ix["mtime"])
                           or os.pread(fd, len(ix["head"]), 0) != ix["head"]
                           or os.pread(fd, len(ix["tail"]), ix["offset"] - len(ix["tail"]))
                           != ix["tail"]):
        ix = None
    if ix is None:
        ix = {"offset": 0, "head": b"", "tail": b"", "ids": set(), "mtime": 0}
    if st.st_size > ix["offset"]:
        chunk = os.pread(fd, st.st_size - ix["offset"], ix["offset"])
        end = chunk.rfind(b"\n") + 1  # an unterminated last line is not a record yet
        for line in chunk[:end].split(b"\n"):
            if line.startswith(_CANON):
                close = line.find(b'"', len(_CANON))
                ix["ids"].add(line[len(_CANON):close].decode())
            elif line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a torn line holds no record
                if isinstance(row, dict) and isinstance(row.get("id"), str):
                    ix["ids"].add(row["id"])
        ix["offset"] += end
        if len(ix["head"]) < _EDGE:
            ix["head"] = os.pread(fd, min(_EDGE, ix["offset"]), 0)
        edge = min(_EDGE, ix["offset"])
        ix["tail"] = (ix["tail"] + chunk[:end])[-edge:] if edge else b""
    ix["mtime"] = st.st_mtime_ns
    _ID_INDEX[key] = ix
    return ix["ids"]


# Vitis csynth's estimate of an hls study: tier ``est_hls`` since 2026-11-24, its clock and
# latency under names of their own (the latency is the worst case at the loops' trip-count
# maximum, not a latency of the unit). Before, it was recorded at tier ``synth_fpga`` with
# ``estimated: true`` beside the Vivado record of the same point, under the measured names.
CSYNTH_TIER = "est_hls"
CSYNTH_METRICS = {"latency_cycles": "latency_max_cycles", "interval_cycles": "interval_max_cycles",
                  "wns_ns": "est_wns_ns", "fmax_mhz": "est_fmax_mhz"}
#: ``tools`` key a reader adds to a record it reads under another tier than it was written
RECORDED_TIER = "recorded_tier"


def legacy_view(rec: dict[str, Any]) -> dict[str, Any]:
    """``rec`` as readers see it (results.md, "Tiers"): a csynth estimate written at tier
    ``synth_fpga`` with ``estimated: true`` (no Vivado in ``tools``; retractions and
    supersessions of one alike) reads as tier ``est_hls`` with the csynth metric names and
    ``tools.recorded_tier = synth_fpga``. Every other record is returned unchanged. The
    file is never rewritten."""
    tools = " ".join(rec.get("tools") or {}).lower()
    # (a pre-1.0 yosys estimate under synth_fpga is the 1.0 migration's M3, est_fpga)
    if rec.get("tier") != "synth_fpga" or rec.get("estimated") is not True or \
            "vivado" in tools or "yosys" in tools:
        return rec
    out = dict(rec)
    out["tier"] = CSYNTH_TIER
    out["tools"] = {**(rec.get("tools") or {}), RECORDED_TIER: "synth_fpga"}
    out["metrics"] = {CSYNTH_METRICS.get(k, k): v for k, v in (rec.get("metrics") or {}).items()}
    return out


def torn_message(why: str) -> str:
    """What a reader says of a line that is not JSON (results.md, "Torn lines")."""
    return (f"not JSON ({why}): a torn line (a write cut short?) or a hand edit; no reader "
            "loads a file with one, since the line may be a retraction. `asp results "
            "validate` lists every such line; `asp results repair` moves them to a side "
            "file, keeping a copy of the whole file")


def load(src: str | Path, *, check: bool = True) -> list[dict[str, Any]]:
    """Every record of ``src`` (a study directory or a ``.jsonl`` file), in file order.
    A missing file is an empty list. With ``check`` each record is validated and the first
    bad line raises ``RecordError`` naming the file and line. Each record is returned as
    :func:`legacy_view` reads it."""
    path = records_path(src)
    _refuse_interrupted(path)
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open() as fh:
        for n, text in enumerate(fh, 1):
            if not text.strip():
                continue
            where = f"{path}:{n}"
            try:
                rec = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RecordError([torn_message(exc.msg)], where) from exc
            rows.append(legacy_view(validate(rec, where) if check else rec))
    return rows
