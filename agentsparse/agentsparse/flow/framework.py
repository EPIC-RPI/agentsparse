"""The framework a study runs on, across the life of a study (study.md, "Framework").

The installed ``agentsparse`` is often a checkout that moves (an integration branch merged
forward while a study measures). Four things follow it:

- **The last passing regression.** A regression that PASSED writes
  ``<build dir>/regress_passed.json``: per ``--through`` step, the framework version with
  its commit (``source.package`` form), the study's commit and the time. ``asp check`` and
  ``asp next`` compare it with the installed framework: when the framework moved since,
  they say so and list what the framework's first-parent history added in between (its
  merge subjects), so a break from a framework change is found the next time either
  command runs, not by bisecting. Without the file the newest passing ``sim_rtl``
  records stand in.
- **A pin.** ``[study] framework = "<commit>"`` in study.toml pins a measurement
  campaign to one framework commit: :func:`pin_problem` says when the installed one is
  another, ``asp regress`` refuses to record then, and ``results.append`` refuses every
  record (``results.records.framework_pin``). Run a pinned checkout with
  ``git -C <agentsparse checkout> worktree add <dir> <commit>`` and
  ``PYTHONPATH=<dir>``; ``--no-record`` runs are never refused. With ``[study]
  framework_pin = "warn"`` (since 2026-11-24) nothing is refused: a record off the
  pin is written with ``tools.framework_pin`` and ``tools.framework_off_pin`` (the
  framework it ran on) and a warning, so a campaign the framework moves under keeps its
  records and says which ran where. An imported document is judged by the framework that
  RAN it when the document names it (``_run_meta.agentsparse``, kept as
  ``tools.framework_ran``), not by the framework that imports it.
- **A move during a run.** :func:`moved_during` compares the framework at a run's end
  with its start (the version every record of the run carries is the start's): a merge
  in the middle of ``asp regress`` is reported.
- **Records across framework commits.** :func:`spread` groups records by the framework
  commit they ran on, and counts those whose ``source.package`` has no commit (written
  before the commit was recorded): ``asp next`` and ``asp results validate`` name the
  commits a study's cited evidence spans.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch
from agentsparse.results import records as rec_mod
from agentsparse.study import Study, build_root

PASSED_FILE = "regress_passed.json"
PKG_DIR = Path(__file__).resolve().parents[1]  # the agentsparse package directory
MAX_SINCE = 12


def split(package: str) -> tuple[str, str, bool]:
    """``0.2.0.dev0+5e6f7a8.dirty`` -> ``("0.2.0.dev0", "5e6f7a8", True)``; no commit:
    ``("0.2.0.dev0", "", False)``."""
    version, _, local = str(package or "").partition("+")
    commit, _, flag = local.partition(".")
    return version, commit, flag == "dirty"


def installed() -> str:
    """The installed framework's version now (``source.package`` form), read afresh: the
    cached :func:`results.records.package_version` is the one this process started with."""
    return rec_mod.package_version.__wrapped__()


def pin_problem(st: Study) -> str:
    """Why the installed framework is not the one ``[study] framework`` pins (``""`` when
    it is, or when nothing is pinned)."""
    return rec_mod.framework_pin(st, installed())


def pin_mode(st: Study) -> str:
    """``refuse`` or ``warn`` (``[study] framework_pin``, results.records.pin_mode)."""
    return rec_mod.pin_mode(st)


def moved_during(start: str) -> str:
    """A warning when the framework checkout moved since ``start`` (a version this
    process recorded with), else ``""``."""
    now = installed()
    if split(now)[:2] == split(start)[:2]:
        return ""
    return (f"WARNING: the framework moved during this run ({start} -> {now}): every record "
            f"says {start}, but files the run read after the move (Tcl, HDL, data) may be "
            "the new commit's. Re-run on one framework (or pin it: study.toml [study] "
            "framework).")


def passed_path(root: Path) -> Path:
    return build_root(root) / PASSED_FILE


def write_passed(root: Path, through: str, point: str, package: str,
                 commit: str | None, recorded: bool) -> Path:
    """Note a PASSED regression of ``through`` at ``point``."""
    path = passed_path(root)
    try:
        doc = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        doc = {}
    doc.setdefault(through, {})[point] = {
        "package": package, "study_commit": commit, "recorded": recorded,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return path


def last_pass(root: Path, rows: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """The newest passing regression of the default point: ``{"package", "through",
    "ts", "from"}`` (``from``: the file, or ``records`` when the newest ok ``sim_rtl``
    record of the base point stands in); None when there is neither."""
    path = passed_path(root)
    best: dict[str, Any] | None = None
    if path.is_file():
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            doc = {}
        for through, pts in doc.items():
            e = (pts or {}).get("default")
            if e and (best is None or e.get("ts", "") > best.get("ts", "")):
                best = {**e, "through": through, "from": str(path)}
    if best is not None or rows is None:
        return best
    sims = [r for r in rows if r.get("tier") == "sim_rtl" and r.get("ok")
            and r.get("role") == "candidate"]
    if not sims:
        return None
    r = max(sims, key=lambda x: x.get("ts", ""))
    return {"package": (r.get("source") or {}).get("package", ""), "through": "sim_rtl",
            "ts": r.get("ts", ""), "from": "records"}


def since(old: str, new: str) -> list[str] | None:
    """The framework's first-parent commits after ``old`` up to ``new`` (``%h %s``), at
    most :data:`MAX_SINCE`; None when git cannot say (not a checkout, unknown commit)."""
    if not old or not new:
        return None
    r = launch.git(["log", "--first-parent", "--format=%h %s", f"{old}..{new}"],
                   cwd=PKG_DIR)
    if not r.ok:
        return None
    return [ln for ln in str(r.stdout).splitlines() if ln.strip()]


UNKNOWN = ("its commit cannot be determined: this agentsparse is not a git checkout (a "
           "downloaded archive?)")


def commit_known() -> bool:
    """Whether the installed framework's commit can be read (a git checkout)."""
    return bool(split(installed())[1])


def drift(root: Path, rows: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """The installed framework against the last passing regression: None when they agree
    or nothing passed yet; else ``{"last", "installed", "since" (list or None),
    "no_commit" (the last pass names no framework commit), "unknown"}``. ``unknown``: the
    installed framework's own commit cannot be read (not a git checkout), so whether it
    moved cannot be said; it is never reported as moved."""
    last = last_pass(root, rows)
    if last is None:
        return None
    now = installed()
    _, old_c, _ = split(last.get("package", ""))
    _, new_c, _ = split(now)
    if not new_c:
        return {"last": last, "installed": now, "no_commit": not old_c, "since": None,
                "unknown": True}
    if old_c and old_c == new_c:
        return None
    return {"last": last, "installed": now, "no_commit": not old_c,
            "since": since(old_c, new_c) if old_c else None}


def drift_lines(d: dict[str, Any]) -> list[str]:
    last = d["last"]
    head = (f"the last passing regression (--through {last['through']}, {last['ts'][:16]}) "
            f"ran on agentsparse {last['package'] or 'unknown'}"
            + (" (no framework commit recorded)" if d["no_commit"] else "")
            + f"; installed now: {d['installed']}")
    out = [head]
    s = d.get("since")
    if s:
        out.append(f"the framework added since ({len(s)} first-parent commit(s)"
                   + (f", first {MAX_SINCE}" if len(s) > MAX_SINCE else "") + "):")
        out += [f"  {ln}" for ln in s[:MAX_SINCE]]
    return out


def spread(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Records by the framework commit they ran on: ``{"commits": {commit: [ids]},
    "no_commit": [ids], "dirty": [ids]}`` (the commit order is the records')."""
    out: dict[str, Any] = {"commits": {}, "no_commit": [], "dirty": []}
    for r in rows:
        _, c, dirty = split((r.get("source") or {}).get("package", ""))
        if not c:
            out["no_commit"].append(r["id"])
        else:
            out["commits"].setdefault(c, []).append(r["id"])
        if dirty:
            out["dirty"].append(r["id"])
    return out


def spread_text(sp: dict[str, Any]) -> str:
    """One sentence for :func:`spread` (``""`` when the records ran on one commit)."""
    parts = []
    if len(sp["commits"]) > 1:
        parts.append(f"span {len(sp['commits'])} framework commits: " + ", ".join(
            f"{c} ({len(ids)}, e.g. {ids[-1]})" for c, ids in sp["commits"].items()))
    if sp["no_commit"]:
        parts.append(f"{len(sp['no_commit'])} carry source.package without the framework "
                     f"commit (e.g. {sp['no_commit'][-1]}): which commit ran them is unknown")
    if sp["dirty"] and parts:  # said beside a spread; alone it is a builder's checkout
        parts.append(f"{len(sp['dirty'])} ran on a modified framework checkout "
                     f"(e.g. {sp['dirty'][-1]})")
    return "; ".join(parts)
