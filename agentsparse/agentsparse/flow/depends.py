"""Files a study takes from another study, pinned (since 2026-11-27).

A unit of a kernel takes its golden arithmetic from the kernel study's emulator; the
framework's ``Golden:`` names a file inside the study, so the unit's study vendored copies
and checked them by hand, and read the kernel study's working tree, which changed under a
run while its own builder edited it. Declared in ``study.toml``::

    [[depends]]
    name   = "kernel"                 # a label for messages and the export directory
    path   = "../my-kernel"           # the other study's checkout, relative to this study
    commit = "1a2b3c4"                # the pinned commit of the other study
    files  = [{ path = "model/emu.py", sha256 = "<hex>", copy = "model/vendor/emu.py" }]

``copy`` (optional) is this study's vendored copy of the file, which its code imports.
What is checked (:func:`check`), never against the other study's working tree:

- **copy**: the vendored copy's digest is the pinned one, else ``MISMATCH`` (the copy was
  edited, or the pin is wrong): the golden step fails;
- **source**: the file at the pinned commit (``git show <commit>:<path>`` in the other
  study's repository) has the pinned digest, else ``MISMATCH``; when the other study is not
  there, or does not hold the commit, a **gap** (``not verified``): the golden step is
  partial, and the vendored copies still stand;
- **moved**: the other study's committed ``HEAD`` holds another version of the file: not a
  failure, a step of ``asp next`` ("re-pin"). Uncommitted edits there are never read.

:func:`export` writes the pinned files from the other study's git objects into
``<build>/<point>/depends/<name>/`` (the run's build directory of its point) and the
golden step names those directories to the tests in ``ASP_DEPENDS`` (``{"<name>":
"<dir>"}``; :func:`pinned` reads it), so a test that wants the other study's code reads it
at the pin. ``asp depends pin NAME PATH COMMIT FILE...`` prints
the ``[[depends]]`` block for a pin (it writes nothing). Contract ``study.md``,
``[[depends]]`` (adopted 2026-11-27), which states the limit below.

**A kernel's layout file** (added 2026-11-27, contract ``study.md``, "``[kernel]``"): a
file entry with ``streams = "<unit>"`` (or a list of the units: one header set serves
them all) pins the kernel study's stream and word layouts
(:mod:`agentsparse.kernel.streams`) for the units this study builds; ``emit`` (optional)
names the forms it takes (``sv``, ``cpp``, ``py``; by default ``sv`` and ``py`` for an rtl
study, ``cpp`` and ``py`` for hls). ``asp kernel streams emit`` writes them from the pinned
bytes to ``hw/rtl/gen/<name>_streams.svh``, ``hw/hls/gen/<name>_streams.h`` and
``model/gen/<name>_streams.py``, and :func:`check` holds them to the pin: a header that is
missing, stamped with other layouts, or not what the pinned layouts generate is a
``MISMATCH`` (the golden step fails), and so are layouts that do not check at the run's
parameter values; with neither the source nor a vendored copy here, the stamps alone are
checked and the pin is a gap (the step is partial); a layout file that moved at the
other study's ``HEAD`` is a "re-pin and regenerate" step that says whether the part this
study's units take changed.

**Limit:** ``git show <commit>:<path>`` reads ``path`` from the root of the repository that
holds the other study, not relative to it: a study in a subdirectory of a larger repository
gets its files reported as not existing. Pin a study that is its own repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KEY = "depends"
ENV = "ASP_DEPENDS"


class DependsError(ValueError):
    """A ``[[depends]]`` entry that cannot be read."""


@dataclass
class PinnedFile:
    path: str  # in the other study
    sha256: str
    copy: str = ""  # this study's vendored copy, relative to its root
    streams: tuple[str, ...] = ()  # a kernel's layout file: the units this study builds
    emit: tuple[str, ...] = ()  # the generated forms this study takes (kernel.emit.FORMS)


@dataclass
class Dependency:
    name: str
    commit: str
    path: str = ""  # the other study's checkout, relative to this study (or absolute)
    files: list[PinnedFile] = field(default_factory=list)


def declared(raw: Mapping[str, Any] | None) -> list[Dependency]:
    """The ``[[depends]]`` entries of a parsed ``study.toml``."""
    entries = (raw or {}).get(KEY) or []
    if isinstance(entries, Mapping):
        entries = [entries]
    out = []
    for i, e in enumerate(entries, 1):
        where = f"study.toml [[{KEY}]] entry {i}"
        if not isinstance(e, Mapping):
            raise DependsError(f"{where}: a table")
        name, commit = str(e.get("name") or "").strip(), str(e.get("commit") or "").strip()
        if not name or not commit:
            raise DependsError(f"{where}: needs name and commit")
        if not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
            # a branch or HEAD moves: a pin is a commit (review of 2026-11-27)
            raise DependsError(f"{where} ({name}): commit = {commit!r} is not a commit hash "
                               "(7 to 40 hex digits; asp depends pin prints one)")
        files = []
        flavor = str(((raw or {}).get("study") or {}).get("flavor") or "rtl")
        for f in e.get("files") or []:
            if not isinstance(f, Mapping) or not f.get("path") or not f.get("sha256"):
                raise DependsError(f"{where} ({name}): each file needs path and sha256")
            files.append(PinnedFile(str(f["path"]), str(f["sha256"]).lower(),
                                    str(f.get("copy") or ""),
                                    *_streams_keys(f, flavor, f"{where} ({name})")))
        if not files:
            raise DependsError(f"{where} ({name}): no files")
        if sum(1 for f in files if f.streams) > 1:
            raise DependsError(f"{where} ({name}): one layout file (streams = ...) per "
                               "dependency: its headers are named after the dependency")
        out.append(Dependency(name, commit, str(e.get("path") or ""), files))
    return out


def _streams_keys(f: Mapping[str, Any], flavor: str,
                  where: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """A file entry's ``streams`` (the unit, or a list of the units this study builds) and
    ``emit`` (the forms), checked."""
    from agentsparse.kernel.emit import DEFAULT_FORMS, FORMS

    raw = f.get("streams")
    units = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
    units = [str(u).strip() for u in units if str(u).strip()]
    if not units:
        if raw not in (None, "", []):
            raise DependsError(f"{where}: streams = {raw!r}: a unit name or a list of them")
        if "emit" in f:
            raise DependsError(f"{where}: emit is for a layout file (streams = \"<unit>\")")
        return (), ()
    for unit in units:
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", unit):
            raise DependsError(f"{where}: streams = {unit!r} is not a unit name")
    if len(set(units)) != len(units):
        raise DependsError(f"{where}: streams names a unit twice")
    forms = f.get("emit")
    if forms is None:
        return tuple(units), tuple(DEFAULT_FORMS.get(flavor, DEFAULT_FORMS["rtl"]))
    if not isinstance(forms, list) or not forms or any(x not in FORMS for x in forms):
        raise DependsError(f"{where}: emit = {forms!r}: a list of {', '.join(FORMS)}")
    return tuple(units), tuple(dict.fromkeys(str(x) for x in forms))


def stem(dep: Dependency) -> str:
    """The generated headers' file stem of a dependency's layout file."""
    return f"{dep.name}_streams"


def layout_files(dep: Dependency) -> list[str]:
    """The generated files a dependency's layout file pin asks for, relative to the study."""
    from agentsparse.kernel.emit import rel_path

    return [rel_path(form, stem(dep)) for f in dep.files if f.streams for form in f.emit]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class _Git:
    returncode: int
    stdout: bytes


def _git(repo: Path, *args: str) -> _Git:
    """``git -C repo args`` through the launch layer (hwtools.launch), stdout as bytes."""
    from agentsparse.hwtools import launch

    try:
        r = launch.git(["-C", str(repo), *args], timeout=60, text=False)
    except OSError:
        return _Git(1, b"")
    out = r.stdout if isinstance(r.stdout, bytes) else (r.stdout or "").encode()
    return _Git(r.returncode if r.returncode is not None else 1, out)


def at_commit(repo: Path, commit: str, path: str) -> bytes | None:
    """The bytes of ``path`` at ``commit`` in ``repo`` (git objects only; None when either
    is not there)."""
    r = _git(repo, "show", f"{commit}:{path}")
    return r.stdout if r.returncode == 0 else None


def source(root: Path, dep: Dependency) -> Path | None:
    """The other study's checkout, when it is a git repository."""
    if not dep.path:
        return None
    p = Path(os.path.expandvars(dep.path)).expanduser()
    p = p if p.is_absolute() else (root / p)
    if not p.is_dir() or _git(p, "rev-parse", "--git-dir").returncode != 0:
        return None
    return p.resolve()


@dataclass
class Finding:
    dep: str
    kind: str  # mismatch | gap | moved | ok
    text: str


def study_params(root: str | Path) -> dict[str, Any]:
    """The study's base parameters (``model/config.py``), ``{}`` when it has none or they
    do not load (the golden step reports that)."""
    try:
        from . import params

        return dict(params.base(root))
    except Exception:  # noqa: BLE001 - no config.py, or a broken one
        return {}


def check(root: str | Path, deps: list[Dependency],
          values: Mapping[str, Any] | None = None) -> list[Finding]:
    """What holds of each pin (module docstring): one :class:`Finding` per problem, one
    ``ok`` per dependency that has none. ``values``: the run's parameters (default: the
    study's base point), at which a pinned layout file must still check; their names are
    what the generated layout headers may read."""
    root = Path(root)
    out: list[Finding] = []
    point: dict[str, Any] | None = dict(values) if values is not None else None
    for dep in deps:
        before = len(out)
        repo = source(root, dep)
        head = None
        if repo is not None:
            r = _git(repo, "rev-parse", "--short", "HEAD")
            head = r.stdout.decode().strip() if r.returncode == 0 else None
        if dep.path and repo is None:
            out.append(Finding(dep.name, "gap", f"{dep.name}: {dep.path} is not a git "
                               "checkout here: the pin is not verified against its source"))
        elif repo is not None and _git(repo, "cat-file", "-e",
                                       f"{dep.commit}^{{commit}}").returncode != 0:
            out.append(Finding(dep.name, "gap", f"{dep.name}: commit {dep.commit} is not in "
                               f"{repo}: the pin is not verified against its source"))
            repo = None
        for f in dep.files:
            if f.streams and point is None:
                point = study_params(root)
            if f.copy:
                cp = root / f.copy
                if not cp.is_file():
                    out.append(Finding(dep.name, "mismatch",
                                       f"{dep.name}: vendored copy {f.copy} is missing"))
                elif digest(cp.read_bytes()) != f.sha256:
                    out.append(Finding(dep.name, "mismatch",
                                       f"{dep.name}: vendored copy {f.copy} differs from the "
                                       f"pinned {f.path}@{dep.commit} (edited, or the pin is "
                                       "wrong)"))
            if repo is None:
                if f.streams:
                    data = _copy_bytes(root, f)
                    if data is None:  # neither the source nor a copy: stamps alone
                        out.append(Finding(dep.name, "gap", f"{dep.name}: layouts {f.path}: "
                                           "neither the other study nor a vendored copy is "
                                           "here: its generated headers are checked by their "
                                           "stamps only"))
                    out += _layout_headers(root, dep, f, data, point or {})
                continue
            pinned = at_commit(repo, dep.commit, f.path)
            if pinned is None or digest(pinned) != f.sha256:
                out.append(Finding(dep.name, "mismatch",
                                   f"{dep.name}: {f.path} at {dep.commit} "
                                   + ("does not exist" if pinned is None else
                                      "does not have the pinned sha256")))
                if f.streams:
                    out += _layout_headers(root, dep, f, None, point or {})
                continue
            if f.streams:
                out += _layout_headers(root, dep, f, pinned, point or {})
            now = at_commit(repo, "HEAD", f.path)
            if now is None or digest(now) != f.sha256:
                if f.streams:
                    out.append(Finding(dep.name, "moved", _layouts_moved(
                        dep, f, head, pinned, now, point or {})))
                    continue
                out.append(Finding(dep.name, "moved",
                                   f"{dep.name}: {f.path} changed since the pin ({dep.commit}"
                                   f" -> HEAD {head}): re-pin when this study should follow"))
        if len(out) == before:
            out.append(Finding(dep.name, "ok", f"{dep.name}: {len(dep.files)} file(s) at "
                               f"{dep.commit} as pinned"))
    return out


def _copy_bytes(root: Path, f: PinnedFile) -> bytes | None:
    """The vendored copy of a pinned file when it holds the pinned bytes."""
    if not f.copy or not (root / f.copy).is_file():
        return None
    data = (root / f.copy).read_bytes()
    return data if digest(data) == f.sha256 else None


def _units(f: PinnedFile) -> str:
    return ", ".join(f.streams)


def layout_header_problems(read, dep: Dependency, f: PinnedFile, pinned: bytes | None,
                           point: Mapping[str, Any]) -> list[str]:
    """Why the generated headers of a pinned layout file are not held to the pin, one text
    each (``[]``: they are). ``read(rel)`` gives a header's text (``None`` when it does not
    exist): the study's file, or its blob at a commit (the kernel study reading a unit at
    its pin, kernel.units). With the pinned bytes, a header must be what they generate
    for the study's parameter names (``point``), and the layouts must check at the point's
    values; without them, its stamp must carry the pinned digest and units."""
    from agentsparse.kernel import emit
    from agentsparse.kernel.streams import LayoutError, loads

    lay = None
    live = set(point)
    if pinned is not None:
        try:
            lay = loads(pinned, f.path, {k: v for k, v in point.items()
                                          if isinstance(v, int) and not isinstance(v, bool)})
            emit.select(lay, f.streams)
        except LayoutError as exc:
            return [f"the pinned layouts {f.path} do not check: {exc}"]
    out = []
    for rel in layout_files(Dependency(dep.name, dep.commit, dep.path, [f])):
        text = read(rel)
        form = next(k for k, (_, sfx) in emit.PLACES.items() if rel.endswith(sfx))
        if text is None:
            why = "missing"
        elif lay is not None:
            why = emit.check_text(text, form, lay, f.streams, live)
        else:
            got = emit.read_stamp(text)
            why = ("carries no stamp of " + emit.GENERATOR if got is None else
                   f"is generated for unit {got['unit']}, not {emit.unit_label(f.streams)}"
                   if got["unit"] != emit.unit_label(f.streams) else
                   f"was generated from layouts {got['sha256'][:12]}, the pin is "
                   f"{f.sha256[:12]}" if got["sha256"] != f.sha256 else "")
        if why:
            out.append(f"{rel} {why}")
    return out


def _layout_headers(root: Path, dep: Dependency, f: PinnedFile, pinned: bytes | None,
                    point: Mapping[str, Any]) -> list[Finding]:
    """:func:`layout_header_problems` of the study's own files, as findings."""

    def read(rel: str) -> str | None:
        p = root / rel
        return p.read_text(errors="replace") if p.is_file() else None

    regen = f"regenerate: asp kernel streams emit --pin {dep.name}"
    return [Finding(dep.name, "mismatch", f"{dep.name}: {why} ({regen})"
                    if not why.startswith("the pinned layouts") else f"{dep.name}: {why}")
            for why in layout_header_problems(read, dep, f, pinned, point)]


def _layouts_moved(dep: Dependency, f: PinnedFile, head: str | None, pinned: bytes,
                   now: bytes | None, point: Mapping[str, Any]) -> str:
    """The "re-pin and regenerate" text of a layout file the other study's HEAD moved:
    whether the part this study's units take changed, or only the stamp would."""
    from agentsparse.kernel import emit
    from agentsparse.kernel.streams import LayoutError, loads

    base = (f"{dep.name}: layouts {f.path} changed since the pin ({dep.commit} -> HEAD "
            f"{head}): re-pin and regenerate (asp depends pin, then asp kernel streams emit "
            f"--pin {dep.name})")
    if now is None:
        return base + "; the file is gone at HEAD"
    try:
        old, new = loads(pinned, f.path), loads(now, f.path)
        # what the headers say but their stamp (the lines naming the layouts' digest)
        parts = [tuple(ln for ln in emit.render(form, lay, f.streams, "x", set(point))
                       .splitlines() if lay.sha256 not in ln)
                 for lay in (old, new) for form in f.emit]
    except LayoutError as exc:
        return base + f"; at HEAD they do not check ({exc})"
    half = len(parts) // 2
    if parts[:half] == parts[half:]:
        return base + f"; the part for {_units(f)} did not change (only the stamp would)"
    return base + f"; the streams of {_units(f)} changed: regenerate, rebuild and re-run"


def summary(root: str | Path, raw: Mapping[str, Any] | None) -> list[str]:
    """One line per pin, for a report's provenance (the dossier's header, the design
    browser's footer): ``kernel (../my-kernel) at 2cf6eae0a1b2, 6 file(s): checked``,
    or what is wrong (``MISMATCH: ...``), not verified here, or moved since. ``[]`` with
    no ``[[depends]]``; an unreadable declaration is said in one line."""
    try:
        deps = declared(raw)
    except DependsError as exc:
        return [f"[[depends]] unreadable: {exc}"]
    if not deps:
        return []
    found = check(root, deps)
    out = []
    for dep in deps:
        mine = [f for f in found if f.dep == dep.name]
        kinds = {f.kind for f in mine}
        state = ("MISMATCH: " + "; ".join(f.text for f in mine if f.kind == "mismatch")
                 if "mismatch" in kinds else
                 "not verified here (the other study is not on this host)" if "gap" in kinds
                 else "checked; the other study moved since the pin" if "moved" in kinds
                 else "checked")
        where = f" ({dep.path})" if dep.path else ""
        out.append(f"{dep.name}{where} at {_long(root, dep)}, {len(dep.files)} file(s): "
                   f"{state}")
    return out


def _long(root: str | Path, dep: Dependency) -> str:
    """The pinned commit, at least 12 hex digits when the other study is here."""
    if len(dep.commit) >= 12:
        return dep.commit[:12]
    repo = source(Path(root), dep)
    if repo is not None:
        r = _git(repo, "rev-parse", f"{dep.commit}^{{commit}}")
        if r.returncode == 0:
            return r.stdout.decode().strip()[:12]
    return dep.commit


def export(root: str | Path, deps: list[Dependency], build: Path) -> dict[str, str]:
    """The pinned files of each dependency whose source is here, from its git objects into
    ``<build>/depends/<name>/<path>``: ``{name: dir}`` (the golden step's ``ASP_DEPENDS``)."""
    root = Path(root)
    out: dict[str, str] = {}
    for dep in deps:
        repo = source(root, dep)
        if repo is None:
            continue
        dest = build / "depends" / dep.name
        ok = True
        for f in dep.files:
            data = at_commit(repo, dep.commit, f.path)
            if data is None or digest(data) != f.sha256:
                ok = False
                continue
            target = dest / f.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if ok:
            out[dep.name] = str(dest)
    return out


def pinned(name: str, path: str = "") -> Path:
    """For a golden test: the directory (or a file in it) the golden step exported
    dependency ``name`` to (``ASP_DEPENDS``). Raises ``LookupError`` outside the flow or
    when the source was not there (the test then uses the vendored copy, or skips)."""
    got = json.loads(os.environ.get(ENV) or "{}")
    if name not in got:
        raise LookupError(f"dependency {name!r} not exported ({ENV} names {sorted(got)})")
    return Path(got[name]) / path


def pin_block(root: str | Path, name: str, path: str, commit: str,
              files: list[str], keep: Mapping[str, PinnedFile] | None = None) -> str:
    """The ``[[depends]]`` block for ``files`` of the study at ``path`` at ``commit``.
    ``keep``: the entries of the pin being replaced, by path: their ``copy``, ``streams``
    and ``emit`` are carried into the new block (a re-pin keeps what the files are for)."""
    repo = source(Path(root), Dependency(name, commit, path, []))
    if repo is None:
        raise DependsError(f"{path} is not a git checkout")
    # the full commit: a short one can turn ambiguous as the other study grows (2026-11-27:
    # pin printed 7 digits)
    full = _git(repo, "rev-parse", f"{commit}^{{commit}}")
    if full.returncode != 0:
        raise DependsError(f"commit {commit} is not in {repo}")
    short = full.stdout.decode().strip()
    lines = ["[[depends]]", f'name   = "{name}"', f'path   = "{path}"',
             f'commit = "{short}"', "files  = ["]
    for f in files:
        data = at_commit(repo, short, f)
        if data is None:
            raise DependsError(f"{f} is not in {repo} at {short}")
        extra = ""
        was = (keep or {}).get(f)
        if was is not None:
            extra += f', copy = "{was.copy}"' if was.copy else ""
            if was.streams:
                extra += (f', streams = "{was.streams[0]}"' if len(was.streams) == 1 else
                          ", streams = [" + ", ".join(f'"{u}"' for u in was.streams) + "]")
            extra += (", emit = [" + ", ".join(f'"{x}"' for x in was.emit) + "]"
                      if was.streams else "")
        lines.append(f'  {{ path = "{f}", sha256 = "{digest(data)}"{extra} }},')
    lines.append("]")
    return "\n".join(lines)
