"""A kernel study's units, the studies that build them, and what holds of each at its pin.

Declared in the kernel study's ``study.toml`` (contract ``study.md``, "``[kernel]``")::

    [kernel]
    streams = "hw/streams.toml"     # the layout file (kernel.streams)

    [[kernel.unit]]
    name   = "lin"                  # a unit of the layout file's [layouts] units
    study  = "../lin"               # optional: the study that builds it (absent: this one)
    commit = "8f5fea9"              # with study: the unit study's pinned commit (a hash)
    top    = "l4_unit"              # optional: its top in that study
    lang   = "rtl"                  # optional: rtl or hls
    provides = ["l4_unit"]          # optional: the module-plan names it stands for
                                    # (default: [top]); each must exist there at the pin

For each unit another study builds, :func:`report` judges that study **at the pinned
commit, by its own reading**: a clone of its git objects at the commit (never its working
tree; under this study's build directory, reused) is read with ``guide.state.read``, the
function ``asp next`` uses, so the failed, dirty, stale and untraceable latest records,
the negative-control verdicts, the passing function records of its own design and the
unpaired candidates are the unit study's own; its mutation survivors and their states are
the dossier's (``dossier.evidence.mutation_rows``, ``survivor_states``); its ``[[depends]]``
are checked as its golden step checks them (``flow.depends.check``, paths resolved from
the unit study), which regenerates its layout headers from the pinned layout bytes.
:class:`Judgement` says what was checked and what was found. It also says whether the
pin is an ancestor of the unit study's ``HEAD`` and how many commits follow it. A
module-plan entry counts as present only when a verified unit provides it (a name of
``provides`` that is a module or HLS part of the unit study at the pin). Nothing checks
that the unit's RTL or C++ uses the generated layout names. Results are cached under the
build directory by unit, commit, layout digest and framework version (not for a modified
framework). Reading and reporting only: no cross-study run is started.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KEY = "kernel"
LANGS = ("rtl", "hls")


class KernelError(ValueError):
    """A ``[kernel]`` declaration that cannot be read."""


@dataclass
class Unit:
    name: str
    study: str = ""  # the unit study's checkout, relative to this study; "" = this study
    commit: str = ""
    top: str = ""
    lang: str = ""
    provides: list[str] = field(default_factory=list)  # module-plan names it stands for


@dataclass
class Kernel:
    streams: str  # the layout file, relative to the study
    units: list[Unit] = field(default_factory=list)

    def other(self) -> list[Unit]:
        return [u for u in self.units if u.study]


def declared(raw: Mapping[str, Any] | None) -> Kernel | None:
    """``[kernel]`` of a parsed ``study.toml``; None when the study declares none."""
    k = (raw or {}).get(KEY)
    if k is None:
        return None
    if not isinstance(k, Mapping):
        raise KernelError("study.toml [kernel] must be a table")
    streams = str(k.get("streams") or "").strip()
    if not streams:
        raise KernelError("study.toml [kernel] streams: the layout file is required")
    entries = k.get("unit") or []
    if isinstance(entries, Mapping):
        entries = [entries]
    out = Kernel(streams)
    for i, e in enumerate(entries, 1):
        where = f"study.toml [[kernel.unit]] entry {i}"
        if not isinstance(e, Mapping) or not str(e.get("name") or "").strip():
            raise KernelError(f"{where}: needs name")
        u = Unit(str(e["name"]).strip(), str(e.get("study") or "").strip(),
                 str(e.get("commit") or "").strip(), str(e.get("top") or "").strip(),
                 str(e.get("lang") or "").strip())
        where += f" ({u.name})"
        if bool(u.study) != bool(u.commit):
            raise KernelError(f"{where}: study and commit go together (a unit another study "
                              "builds is pinned to a commit of it)")
        if u.commit and not re.fullmatch(r"[0-9a-fA-F]{7,40}", u.commit):
            raise KernelError(f"{where}: commit = {u.commit!r} is not a commit hash")
        if u.lang and u.lang not in LANGS:
            raise KernelError(f"{where}: lang = {u.lang!r}: rtl or hls")
        prov = e.get("provides")
        if prov is not None and (not isinstance(prov, list) or not all(
                isinstance(x, str) and re.fullmatch(r"[A-Za-z_]\w*", x) for x in prov)):
            raise KernelError(f"{where}: provides = {prov!r}: a list of module names")
        u.provides = list(prov) if prov is not None else ([u.top] if u.top else [])
        if any(x.name == u.name for x in out.units):
            raise KernelError(f"{where}: declared twice")
        out.units.append(u)
    return out


# --- git objects of another study -----------------------------------------------------------


def _git(repo: Path, *args: str) -> tuple[int, bytes]:
    from agentsparse.flow.depends import _git as git

    r = git(repo, *args)
    return r.returncode, r.stdout


def _show(repo: Path, commit: str, path: str) -> bytes | None:
    code, out = _git(repo, "show", f"{commit}:{path}")
    return out if code == 0 else None


def repository(root: Path, path: str) -> Path | None:
    """The study at ``path`` (relative to ``root``) when it is a git repository here."""
    p = Path(path).expanduser()
    p = p if p.is_absolute() else root / p
    if not p.is_dir() or _git(p, "rev-parse", "--git-dir")[0] != 0:
        return None
    return p.resolve()


NO_NAME_CHECK = "use of the generated layout names in its RTL or C++ not checked"


@dataclass
class Judgement:
    """A unit study at its pinned commit, as its own ``asp next`` and dossier read it."""

    records: int = 0
    function_tiers: list[str] = field(default_factory=list)  # passing, its own design
    failed: list[str] = field(default_factory=list)  # latest of a point, not passed (any)
    cited: list[str] = field(default_factory=list)  # ... of them cited (no excuse here)
    dirty: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)  # every cause the unit's asp next counts
    unknown: list[str] = field(default_factory=list)
    controls: list[str] = field(default_factory=list)  # "variant: state"
    control_problems: list[str] = field(default_factory=list)
    survivors: int = 0
    survivor_states: dict[str, int] = field(default_factory=dict)  # justified, open, none
    mutation_stale_only: int = 0  # mutation rows whose every run is stale
    unpaired: int = 0
    frameworks: int = 0  # framework commits the cited (or latest) evidence ran on
    depends_problems: list[str] = field(default_factory=list)  # its own pins, at the pin
    depends_notes: list[str] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)  # modules and HLS parts at the pin
    point: dict[str, Any] = field(default_factory=dict)  # its base parameters at the pin
    error: str = ""

    def problems(self) -> list[str]:
        out = []
        if self.error:
            out.append(self.error)
        if not self.function_tiers:
            out.append("no passing function record of its own design")
        for what, ids in (("failed", self.failed), ("dirty", self.dirty),
                          ("stale", self.stale), ("of unknown commit", self.unknown)):
            if ids:
                extra = (f" ({len(self.cited)} of them cited as negative results)"
                         if what == "failed" and self.cited else "")
                out.append(f"{len(ids)} {what} latest record(s){extra}")
        out += self.control_problems + self.depends_problems
        return out

    @property
    def healthy(self) -> bool:
        return not self.problems()

    def text(self) -> str:
        """What was checked and what was found, in one clause."""
        ladder = (f"function to {self.function_tiers[-1]}" if self.function_tiers
                  else "")
        notes = [ladder] if ladder else []
        if self.controls:
            notes.append("controls " + ", ".join(self.controls))
        if self.survivors:
            st = self.survivor_states
            notes.append(f"mutation: {self.survivors} survivor(s), "
                         f"{st.get('none', 0)} with no state recorded"
                         + (f", {st['open']} open" if st.get("open") else "")
                         + (f", {st['justified']} justified" if st.get("justified") else ""))
        if self.mutation_stale_only:
            notes.append(f"{self.mutation_stale_only} mutation row(s) stale only")
        if self.unpaired:
            notes.append(f"{self.unpaired} candidate(s) without a baseline pair")
        if self.frameworks > 1:
            notes.append(f"its evidence spans {self.frameworks} framework commits")
        notes += self.depends_notes
        head = ("its own asp next finds a passing function record and no failed, dirty, "
                "stale or untraceable latest record, no uncaught negative control and none of "
                "its own pins off" if self.healthy else
                "NOT healthy by its own reading: " + "; ".join(self.problems()))
        return (f"at the pin, {head} ({self.records} records"
                + ("; " + "; ".join(notes) if notes else "") + ")")


_JUDGING = False  # a unit study's own [kernel] is not judged while it is being judged


def _framework() -> str:
    from agentsparse.flow import framework

    try:
        return framework.installed()
    except Exception:  # noqa: BLE001
        return ""


def materialize(repo: Path, full: str, cache: Path) -> Path:
    """A clone of ``repo``'s git objects checked out at ``full``, under ``cache`` (made
    once and reused; the unit study's own checkout is never read or written)."""
    from agentsparse.hwtools import launch

    dest = cache / f"{repo.name}-{_tag(repo)}-{full[:12]}"
    if dest.is_dir() and _git(dest, "rev-parse", "HEAD")[1].decode().strip() == full:
        code, status = _git(dest, "status", "--porcelain")
        if code == 0 and not status.strip():  # a failing status (objects gone) is not clean
            return dest
    if dest.exists():
        import shutil

        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = launch.git(["clone", "-q", "--shared", "--no-checkout", str(repo), str(dest)],
                   timeout=300)
    if r.returncode != 0:
        raise OSError(f"git clone of {repo} failed (does it still hold commit {full[:12]}?)")
    if _git(dest, "-c", "advice.detachedHead=false", "checkout", "-q", "--detach",
            full)[0] != 0:
        raise OSError(f"git checkout {full} in a clone of {repo} failed")
    return dest


# environment a kernel's own run sets for itself, which must not reach the read of a unit
# study (one-run parameter overrides, its pinned exports, its role and variant)
STUDY_ENV = ("ASP_PARAMS", "ASP_DEPENDS", "ASP_ROLE", "ASP_VARIANT", "ASP_STANDS_FOR")


class _unit_scope:
    """Around a read of a unit study at its pin (review of 2026-11-27): the kernel's
    study-scoped environment cleared, and ``sys.path`` and the modules imported from the
    unit's clone (its ``model/config.py`` executes here) put back afterwards, so nothing
    of the unit stays in the kernel's process."""

    def __init__(self, at: Path) -> None:
        self.at = str(Path(at).resolve())

    def __enter__(self) -> None:
        import os
        import sys

        self.env = {k: os.environ.pop(k) for k in STUDY_ENV if k in os.environ}
        self.path = list(sys.path)
        self.mods = set(sys.modules)

    def __exit__(self, *exc: object) -> None:
        import os
        import sys

        os.environ.update(self.env)
        sys.path[:] = self.path
        for name in set(sys.modules) - self.mods:
            f = str(getattr(sys.modules.get(name), "__file__", "") or "")
            if f.startswith(self.at):
                sys.modules.pop(name, None)


def _tag(path: Path) -> str:
    """Eight hex digits of a resolved path: two checkouts of one name stay apart."""
    import hashlib

    return hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:8]


def judge(repo: Path, full: str, cache: Path) -> Judgement:
    """:class:`Judgement` of the study in ``repo`` at commit ``full``."""
    global _JUDGING
    from agentsparse import results
    from agentsparse.dossier import staleness
    from agentsparse.dossier.evidence import is_mutation, mutation_rows, survivor_states
    from agentsparse.flow import depends
    from agentsparse.guide import state as gstate
    from agentsparse.results.query import passed

    out = Judgement()
    try:
        at = materialize(repo, full, cache)
    except OSError as exc:
        out.error = f"cannot be read at the pin ({exc})"
        return out
    was, _JUDGING = _JUDGING, True
    try:
        with _unit_scope(at):
            st = gstate.read(at, lint=False)
    finally:
        _JUDGING = was
    if st.study is None:
        out.error = f"no study at the pin ({st.error})"
        return out
    every = results.load(at)
    out.records = len(results.active(every))
    out.function_tiers = list(st.base_tiers.get("function", []))
    out.failed = [r["id"] for r in st.latest if not passed(r) and not is_mutation(r)]
    out.cited = [r["id"] for r in st.negative if r["id"] in out.failed]
    out.dirty = [r["id"] for r in st.dirty]
    out.stale = list(dict.fromkeys([r["id"] for r, _ in st.stale]
                                   + [r["id"] for r, _ in st.stale_checker]
                                   + [r["id"] for r, _, _ in st.cites_superseded]))
    out.unknown = [r["id"] for r in st.unknown]
    out.controls = [f"{v.variant} {v.state}" for v in st.controls]
    out.control_problems = [f"negative control {v.variant} {v.state}" for v in st.controls
                            if v.problem]
    if st.control_error:
        out.control_problems.append(f"[[negative_control]] unreadable: {st.control_error}")
    out.unpaired = len(st.unpaired)
    out.frameworks = len((st.framework_spread or {}).get("commits") or {})
    out.modules = sorted(gstate.present_modules(st))
    with _unit_scope(at):
        out.point = {k: v for k, v in depends.study_params(at).items()
                     if isinstance(v, (int, float, str, bool))}
    # its own pins, checked as its golden step checks them (paths from the unit study)
    try:
        deps = depends.declared(st.study.raw)
        for d in deps:
            if d.path and not Path(d.path).is_absolute():
                d.path = str((repo / d.path).resolve())
        with _unit_scope(at):
            found = depends.check(at, deps)
        for f in found:
            if f.kind == "mismatch":
                out.depends_problems.append(f"its pin {f.text}")
            elif f.kind in ("gap", "moved"):
                out.depends_notes.append(f"its pin {f.kind}: {f.text}")
    except depends.DependsError as exc:
        out.depends_problems.append(f"its [[depends]] does not read ({exc})")
    # mutation survivors, as its dossier reads them
    done = [r for r in results.active(every) if is_mutation(r) and r.get("ok")]
    if done:
        from agentsparse.results.retracts import SUPERSEDED_BY

        sup = {rid: str((by[-1].get("tools") or {}).get(SUPERSEDED_BY, "?"))
               for rid, by in results.superseded(every).items()}
        check = staleness.Checker(at, every, set(results.withdrawn(every)), superseded=sup)
        try:
            rows = mutation_rows(done, check, repo)
        finally:
            check.close()
        surv = [x for row in rows for x in row[3]]
        dec = at / "decisions.md"
        states = survivor_states(dec.read_text(errors="replace") if dec.is_file() else "",
                                 surv, at)
        out.survivors = len(surv)
        out.survivor_states = {k: sum(1 for x in surv if states.get(x, "none") == k)
                               for k in ("justified", "open", "none")}
        out.mutation_stale_only = sum(1 for row in rows if not row[2])
    return out


@dataclass
class UnitReport:
    unit: Unit
    produces: list[str] = field(default_factory=list)
    consumes: list[str] = field(default_factory=list)
    repo: Path | None = None
    commit: str = ""  # the pin, 12 hex digits when the study is here
    full: str = ""
    after: int = 0  # the unit study's commits after the pin (when the pin is an ancestor)
    ancestry: str = ""  # "": the pin is an ancestor of its HEAD; else what holds
    health: Judgement | None = None
    layouts: str = ""  # current | older | values | not pinned | elsewhere | unknown ("": here)
    layouts_text: str = ""
    provided: list[str] = field(default_factory=list)  # provides names found at the pin
    problems: list[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        """Its study is here with the pinned commit, and it was judged there."""
        return self.repo is not None and self.health is not None and not self.health.error

    @property
    def healthy(self) -> bool:
        """Verified, healthy by its own reading, and built against this kernel's layouts as
        they are now, at the kernel's values of their parameters."""
        return self.verified and self.health.healthy and self.layouts == "current"

    def line(self) -> str:
        u = self.unit
        what = ", ".join(x for x in (u.lang, f"top {u.top}" if u.top else "") if x)
        if not u.study:
            return f"{u.name}: this study's" + (f" ({what})" if what else "")
        head = f"{u.name} ({u.study} at {self.commit or u.commit}" + (
            f", {what})" if what else ")")
        if self.repo is None:
            return head + ": the study is not here or lacks the commit; not verified"
        parts = [self.health.text() if self.health else "", self.layouts_text,
                 NO_NAME_CHECK]
        missing = [x for x in u.provides if x not in self.provided]
        if u.provides:
            parts.append("provides " + ", ".join(self.provided or ["nothing"])
                         + (f" (not at the pin: {', '.join(missing)})" if missing else ""))
        if self.ancestry:
            parts.append(self.ancestry)
        elif self.after:
            parts.append(f"{self.after} commit(s) of it after the pin")
        return head + ": " + "; ".join(p for p in parts if p)


def report(root: str | Path, raw: Mapping[str, Any] | None) -> tuple[list[UnitReport], list[str]]:
    """One :class:`UnitReport` per declared unit, and the declaration's problems (an
    unreadable ``[kernel]``, a layout file that does not check, a unit the layouts do not
    name or one they name with no ``[[kernel.unit]]`` entry)."""
    from .streams import LayoutError, load

    root = Path(root)
    if _JUDGING:
        return [], []
    try:
        k = declared(raw)
    except KernelError as exc:
        return [], [str(exc)]
    if k is None:
        return [], []
    problems: list[str] = []
    lay = None
    try:
        lay = load(root / k.streams, k.streams)
    except LayoutError as exc:
        problems.append(f"layouts: {exc}")
    current = (root / k.streams).read_bytes() if (root / k.streams).is_file() else None
    if lay is not None:
        for u in k.units:
            if u.name not in lay.units:
                problems.append(f"[[kernel.unit]] {u.name} is not in the layouts' units "
                                f"({k.streams} [layouts] units)")
        missing = [n for n in lay.units if n not in {u.name for u in k.units}]
        if missing:
            problems.append("units of the layouts with no [[kernel.unit]] entry (built "
                            "where?): " + ", ".join(missing))
    out = []
    for u in k.units:
        rep = UnitReport(u)
        if lay is not None and u.name in lay.units:
            prod, cons = lay.of_unit(u.name)
            rep.produces = [s.name for s in prod]
            rep.consumes = [s.name for s in cons]
        if u.study:
            _other(root, k, u, rep, current)
        out.append(rep)
    return out, problems


def plan_names(reports: list[UnitReport]) -> set[str]:
    """The module-plan names verified units provide at their pins."""
    return {n for r in reports if r.unit.study and r.verified for n in r.provided}


def unverified_names(reports: list[UnitReport]) -> set[str]:
    """Names declared units of other studies would provide but that are not verified."""
    return {n for r in reports if r.unit.study for n in r.unit.provides} - plan_names(reports)


def _cache_dir(root: Path) -> Path:
    """Where this kernel study keeps its unit clones and judgements: under its build
    directory, in a directory of its own resolved path, so a copy of the study whose
    ``[build] dir`` or name is the original's never shares them (review of 2026-11-27)."""
    from agentsparse import study as study_mod

    try:
        base = study_mod.build_root(root)
    except Exception:  # noqa: BLE001 - a site error is said by the commands that build
        base = root / "build"
    return base / "kernel-units" / f"{Path(root).resolve().name}-{_tag(root)}"


def _other(root: Path, k: Kernel, u: Unit, rep: UnitReport, current: bytes | None) -> None:
    from agentsparse.flow import depends

    repo = repository(root, u.study)
    if repo is None or _git(repo, "cat-file", "-e", f"{u.commit}^{{commit}}")[0] != 0:
        rep.problems.append(f"{u.name}: {u.study} is not a git checkout here, or lacks "
                            f"commit {u.commit}")
        return
    rep.repo = repo
    full = _git(repo, "rev-parse", f"{u.commit}^{{commit}}")[1].decode().strip()
    rep.full, rep.commit = full, full[:12]
    head = _git(repo, "rev-parse", "HEAD")[1].decode().strip()
    if _git(repo, "merge-base", "--is-ancestor", full, "HEAD")[0] == 0:
        code, n = _git(repo, "rev-list", "--count", f"{full}..HEAD")
        rep.after = int(n.decode().strip() or 0) if code == 0 else 0
    elif _git(repo, "merge-base", "--is-ancestor", "HEAD", full)[0] == 0:
        rep.ancestry = (f"its HEAD ({head[:12]}) is behind the pin: the pin is on no commit "
                        "the study has checked out")
    else:
        rep.ancestry = (f"the pin is off its branch: not an ancestor of its HEAD "
                        f"({head[:12]})")
    now = depends.digest(current) if current is not None else ""
    cache = _cache_dir(root)
    rep.health = _judged(repo, full, cache)
    # what depends on this kernel's declaration and files: every call
    rep.provided = [x for x in u.provides if x in rep.health.modules]
    rep.layouts, rep.layouts_text = _layouts(root, k, u, repo, full, now, rep.health)


def _judged(repo: Path, full: str, cache: Path) -> Judgement:
    """:func:`judge`, cached by what it depends on alone: the unit repository (its
    resolved path), the commit and the framework version (none for a modified
    framework). The kernel's declaration, files and environment are not in it: what
    depends on them is computed per call (review of 2026-11-27)."""
    fw = _framework()
    key = cache / f"judged-{repo.name}-{_tag(repo)}-{full[:16]}-{fw.replace('+', '_')}.json"
    use = bool(fw) and not fw.endswith(".dirty")
    if use and key.is_file():
        try:
            return Judgement(**json.loads(key.read_text()))
        except (OSError, ValueError, TypeError):
            pass
    got = judge(repo, full, cache)
    if use and not got.error:
        try:
            key.parent.mkdir(parents=True, exist_ok=True)
            key.write_text(json.dumps(got.__dict__))
        except OSError:
            pass
    return got


def _layouts(root: Path, k: Kernel, u: Unit, repo: Path, full: str, now: str,
             judged: Judgement) -> tuple[str, str]:
    """Whether the unit was built against this study's layout file as it is now: its own
    pin of it holds the current digest, and its headers at the pin are what those layouts
    generate (:func:`flow.depends.layout_header_problems`, the unit's own check, on the
    header blobs at the pin)."""
    from agentsparse.flow import depends

    try:
        raw = tomllib.loads((_show(repo, full, "study.toml") or b"").decode())
        deps = depends.declared(raw)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, depends.DependsError) as exc:
        return "unknown", f"its [[depends]] does not read ({exc})"
    pins = [(d, f) for d in deps for f in d.files if f.streams and f.path == k.streams]
    if not pins:
        return "not pinned", f"does not pin the layouts ({k.streams}) through [[depends]]"
    d, f = pins[0]
    if d.path and repository(repo, d.path) != root.resolve():
        return "elsewhere", f"pins the layouts of {d.path}, not of this study"
    if u.name not in f.streams:
        return "unknown", (f"its pin of the layouts is for {', '.join(f.streams)}, not "
                           f"{u.name}")
    if f.sha256 != now:
        return "older", (f"built against older layouts ({f.sha256[:12]}; this study's "
                         f"{k.streams} is {now[:12]})")
    pinned = _show(root, d.commit, k.streams)
    if pinned is None or depends.digest(pinned) != f.sha256:
        pinned = (root / k.streams).read_bytes()  # the current file has the pinned digest
    point = judged.point

    def read(rel: str) -> str | None:
        data = _show(repo, full, rel)
        return data.decode(errors="replace") if data is not None else None

    bad = depends.layout_header_problems(read, d, f, pinned, point)
    if bad:
        return "older", ("pins the current layouts but its headers at the pin are not what "
                         "they generate: " + "; ".join(bad))
    # the values the unit was built at, against the kernel's (review of 2026-11-27: a unit
    # at W_E = 8 against the kernel's 16 read "current")
    from .streams import LayoutError, loads

    try:
        defaults = loads(pinned, k.streams).params
    except LayoutError:
        defaults = {}
    with _unit_scope(root):
        mine = depends.study_params(root)
    unit_at = {n: point.get(n, v) for n, v in defaults.items()}
    kernel_at = {n: mine.get(n, v) for n, v in defaults.items()}
    at = ", ".join(f"{n}={v}" for n, v in unit_at.items())
    off = [f"{n}={unit_at[n]} where the kernel is at {kernel_at[n]}" for n in defaults
           if unit_at[n] != kernel_at[n]]
    if off:
        return "values", (f"its headers at the pin are what the current layouts "
                          f"({now[:12]}) generate, but at other values: " + "; ".join(off))
    return "current", (f"its headers at the pin are what the current layouts ({now[:12]}) "
                       "generate" + (f", at {at}" if at else ""))
