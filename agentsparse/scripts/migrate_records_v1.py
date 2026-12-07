#!/usr/bin/env python3
"""One-time migration of records files to the 1.0 contracts (docs/contracts/results.md,
"Migration").

Before 1.0, readers carried *legacy readings*: rules that read a record written under an
older contract as if it followed the current one (the memory preset of a memory-model
record, the clock stated only in a note, a replay record's module, a yosys estimate under
``synth_fpga``, a candidate sitting at the baseline point, ...). This script writes each
reading into the records once, so the readings can be deleted. It applies exactly what the
readers apply today, nothing more; the gate below checks that the readers' view of the old
file and the plain view of the new file agree.

Rewrites, per record (retraction records are copied unchanged):

- M1  memory-model result without ``params.memory``: the preset its legacy reading gives
      (``hbm_u280``, or the preset its variant named, which leaves the variant).
- M2  replay record whose ``unit`` is not the module it is about: ``unit`` = that module
      (``results.module_of`` with the study's cell names).
- M3  yosys estimate under ``tier: synth_fpga``: ``tier: est_fpga``.
- M4a replay cost record with ``params.CLK_MHZ``: renamed ``clk_mhz`` (dropped when an
      equal ``clk_mhz`` is already there).
- M4b timed cost measurement stating its clock only in its note (``at <N> MHz``):
      ``params.clk_mhz`` = N (a float, as the flow writes it). No note clock: left, listed.
- M4c legacy clock search (a cost record whose only metric is ``fmax_mhz``, or whose note
      starts ``clock search``) without ``tools.clock_search``: ``tools.clock_search``.
- M5  power metric without an activity source: on a record with nothing else, or a
      retracted one, ``workload: "default-activity"``; on an active record that also holds
      area or timing (with an empty workload), the power metrics move to a companion
      record right after it (same point, ``workload: "default-activity"``, a deterministic
      id) and the original keeps its id and its area and timing.
- M7  candidate (not a projection) at the study's ``[baseline] params``: ``role: baseline``.
- M8  completed mutation run (``mutants_total > 0``) with ``ok: false``: ``ok: true``.
- M9  projection without ``tools.projection_label``: the label its stated inputs give.
- M6  unlabelled record that a later labelled record re-recorded (the dossier's
      *superseded* reading, after the rewrites above): retracted, by a retraction record
      appended at the end; ``record:<id>`` citations of it move to the labelled record.
- M10 cell sidecars with a ``file.py:function`` twin are listed with their dotted form,
      never rewritten (they are generated files of the study, and a rewritten sidecar
      stales every record that consumed it).

The file is kept beside as ``records.pre-v1.jsonl`` (never overwritten) and line 1 of the
new file is a *migration record* naming it and its sha256 (``migrates:`` artifact, kind
``migration``; ``results.active`` leaves it out). A file whose line 1 is already a 1.0
migration record is left alone, so running twice changes nothing; a file in which an id
appears twice is refused. The rewrite holds the records file's append lock and, once the
flushed copy of the original exists, rewrites the file in place
(``results.records.rewrite``), so a concurrent ``append`` (of any framework version)
waits and then lands after the migrated lines; a crash in the rewrite leaves the copy.

    python scripts/migrate_records_v1.py [--dry-run] [--json] TARGET...

TARGET: a study directory (``results/records.jsonl``) or a ``.jsonl`` file. Exit status 1
when a gate fails (the file is then not written), 0 otherwise.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agentsparse import __version__, results
from agentsparse import study as study_mod
from agentsparse.results import conventions, retracts
from agentsparse.results.validate import problems as schema_problems

Row = dict[str, Any]

VERSION = "1.0"
SCRIPT = "scripts/migrate_records_v1.py"
PRE_SUFFIX = ".pre-v1.jsonl"

# ── the legacy readings, frozen here as the readers applied them before 1.0 ─────────────

LEGACY_MEMORY = "hbm_u280"  # results.records.LEGACY_MEMORY
LEGACY_PRESETS = ("hbm_u280_banks2", "hbm_u280_banks")
NOTE_CLOCK_TIERS = ("est_fpga", "synth_fpga", "route_fpga", "synth_asic", "route_asic")
NOTE_CLOCK = re.compile(r"\bat (\d+(?:\.\d+)?) MHz\b")  # results.query._NOTE_CLOCK
REPLAY_SCOPE_MODULE = {"core": "replay_core", "datapath": "replay_datapath",
                       "capture": "replay_core"}
POWER_METRICS = conventions.POWER_METRICS
# metrics that belong with power in a companion record (results.md: activity coverage)
POWER_COMPANIONS = ("activity_coverage",)


def legacy_memory(rec: Row) -> tuple[Row, bool]:
    """M1 (``results.records.legacy_memory``)."""
    if not conventions.on_memory_model(rec) or "memory" in (rec.get("params") or {}):
        return rec, False
    preset, variant = LEGACY_MEMORY, rec.get("variant")
    for name in LEGACY_PRESETS:
        if variant == name or (variant or "").endswith("+" + name):
            preset = name
            variant = variant[: -len(name) - 1] if variant != name else None
            break
    out = {**rec, "params": {**(rec.get("params") or {}), "memory": preset}}
    if variant:
        out["variant"] = variant
    else:
        out.pop("variant", None)
    return out, True


def is_legacy_estimate(rec: Row) -> bool:
    """M3 (``dossier.evidence.is_legacy_estimate``)."""
    tools = " ".join(rec.get("tools", {})).lower()
    return (rec.get("tier") == "synth_fpga" and rec.get("estimated") is True
            and "yosys" in tools and "vivado" not in tools)


def is_legacy_clock_search(rec: Row) -> bool:
    """M4c (the heuristic half of ``results.kind_of`` before 1.0)."""
    metrics = rec.get("metrics") or {}
    tools = rec.get("tools") or {}
    if "clock_search" in tools or (rec.get("params") or {}).get("SEARCH") == "fmax":
        return False
    if "mutants_total" in metrics or retracts.is_retraction(rec):
        return False
    note = str(rec.get("note") or "")
    return rec.get("link") == "cost" and (set(metrics) == {"fmax_mhz"}
                                          or note.startswith("clock search"))


def module_of(rec: Row, cell_names: set[str]) -> str:
    """M2 (``results.module_of``)."""
    unit = str(rec.get("unit", ""))
    if rec.get("harness") != "replay":
        return unit
    scope = (rec.get("params") or {}).get("SCOPE")
    if scope in REPLAY_SCOPE_MODULE:
        return REPLAY_SCOPE_MODULE[scope]
    variant = rec.get("variant")
    if scope in ("cell", "model") and variant and variant != unit and variant in cell_names:
        return str(variant)
    return unit


def at_baseline_point(rec: Row, baseline: dict[str, Any]) -> bool:
    """M7 (``dossier.evidence.at_baseline_point``)."""
    params = rec.get("params", {})
    for k, v in baseline.items():
        if isinstance(v, str) and v.startswith("@"):
            if v[1:] not in params:
                return False
            v = params[v[1:]]
        if k not in params or params[k] != v:
            return False
    return bool(baseline)


def stated_label(rec: Row) -> str:
    """M9: what ``dossier.evidence.stated_label`` shows for a projection without a label,
    plus its text settings, which the old ``projection_key`` also compared."""
    m = rec.get("metrics", {})
    label = ", ".join(f"{k[len('assumed_'):]}={_fmt(v.get('value'))}"
                      for k, v in sorted(m.items()) if k.startswith("assumed_"))
    settings = str((rec.get("tools") or {}).get("projection_settings", ""))
    return label + (f"; {settings}" if settings else "")


def _old_projection_label(rec: Row) -> str:
    """The identity the old ``projection_key`` gave a projection without a label."""
    assumed = sorted((k, json.dumps(v.get("value"))) for k, v in
                     rec.get("metrics", {}).items() if k.startswith("assumed_"))
    return json.dumps([assumed, (rec.get("tools") or {}).get("projection_settings", "")])


def _point(rec: Row) -> tuple:
    return (rec.get("unit"), rec.get("variant", ""), rec.get("role"), rec.get("workload", ""),
            json.dumps(rec.get("params", {}), sort_keys=True))


def _fmt(v: Any) -> str:
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _measurement_key(rec: Row) -> tuple:
    """``dossier.evidence.measurement_key`` (M6)."""
    return (rec["link"], rec["tier"], rec["unit"], rec["role"], rec["harness"],
            rec.get("workload", ""), json.dumps(rec.get("params", {}), sort_keys=True),
            results.projection_key(rec), results.kind_of(rec))


def _values(rec: Row) -> dict[str, Any]:
    return {k: (m.get("value") if isinstance(m, dict) else m)
            for k, m in rec.get("metrics", {}).items()}


def superseded(rows: list[Row]) -> dict[str, str]:
    """M6 (``dossier.evidence.superseded``): unlabelled id -> the later labelled id."""
    labelled: dict[tuple, list[tuple[int, Row]]] = {}
    for i, r in enumerate(rows):
        if r.get("variant"):
            labelled.setdefault(_measurement_key(r), []).append((i, r))
    out: dict[str, str] = {}
    for i, r in enumerate(rows):
        if r.get("variant"):
            continue
        va = _values(r)
        for j, x in labelled.get(_measurement_key(r), []):
            vb = _values(x)
            common = set(va) & set(vb)
            if j > i and common and all(va[k] == vb[k] for k in common):
                out[r["id"]] = x["id"]
                break
    return out


# ── the plan ────────────────────────────────────────────────────────────────────────────


@dataclass
class Context:
    """What the readings need from the study around a records file."""

    baseline: dict[str, Any] = field(default_factory=dict)
    cells: set[str] = field(default_factory=set)
    where: Path | None = None  # the records file's directory (retraction provenance)


@dataclass
class Plan:
    rows: list[Row]                    # the migrated rows, migration record not included
    changed: set[str]                  # ids of records whose stored line changes
    counts: Counter = field(default_factory=Counter)
    left: list[str] = field(default_factory=list)  # what could not be converted, and why


def _companion_id(rec: Row, taken: set[str]) -> str:
    stamp = rec["id"].rsplit("-", 1)[0]
    salt = 0
    while True:
        tag = f"{rec['id']}:pwr" + (f":{salt}" if salt else "")
        cid = f"{stamp}-{hashlib.sha256(tag.encode()).hexdigest()[:6]}"
        if cid not in taken:
            return cid
        salt += 1


def _rewrite(r: Row, ctx: Context, counts: Counter, left: list[str]) -> Row:
    """M1, M3, M4a-c, M2, M7, M8, M9 on one (non-retraction) record."""
    rid = r["id"]
    r, moved = legacy_memory(r)
    counts["M1_memory"] += moved
    if is_legacy_estimate(r):
        r = {**r, "tier": "est_fpga"}
        counts["M3_est_fpga"] += 1
    params = dict(r.get("params") or {})
    if r.get("harness") == "replay" and r.get("link") == "cost" and "CLK_MHZ" in params:
        if "clk_mhz" not in params:
            params["clk_mhz"] = params.pop("CLK_MHZ")
            r = {**r, "params": params}
            counts["M4a_clk_renamed"] += 1
        elif params["clk_mhz"] == params["CLK_MHZ"]:
            params.pop("CLK_MHZ")
            r = {**r, "params": params}
            counts["M4a_clk_dup_dropped"] += 1
        else:
            left.append(f"{rid}: clk_mhz {params['clk_mhz']} and CLK_MHZ "
                        f"{params['CLK_MHZ']} differ (left as is)")
    if is_legacy_clock_search(r):
        r = {**r, "tools": {**r.get("tools", {}), "clock_search": "binary"}}
        counts["M4c_clock_search"] += 1
    params = r.get("params") or {}
    if (results.kind_of(r) == "measurement" and r.get("link") == "cost"
            and r.get("tier") in NOTE_CLOCK_TIERS
            and not any(k in params for k in ("clk_mhz", "CLK_MHZ"))):
        m = NOTE_CLOCK.search(str(r.get("note") or ""))
        if m:
            r = {**r, "params": {**params, "clk_mhz": float(m.group(1))}}
            counts["M4b_clock_from_note"] += 1
        else:
            counts["M4b_no_clock_stated"] += 1
    module = module_of(r, ctx.cells)
    if module != r.get("unit"):
        r = {**r, "unit": module}
        counts["M2_unit_module"] += 1
    if (ctx.baseline and r.get("role") == "candidate" and r.get("link") != "projection"
            and at_baseline_point(r, ctx.baseline)):
        r = {**r, "role": "baseline"}
        counts["M7_role_baseline"] += 1
    total = results.value(r, "mutants_total")
    if isinstance(total, int | float) and total > 0 and r.get("ok") is False:
        r = {**r, "ok": True}
        counts["M8_mutation_ok"] += 1
    if r.get("link") == "projection" and "projection_label" not in (r.get("tools") or {}):
        r = {**r, "tools": {**r.get("tools", {}), "projection_label": stated_label(r)}}
        counts["M9_projection_label"] += 1
    return r


def plan(rows: list[Row], ctx: Context) -> Plan:
    """The migrated rows of ``rows`` (a whole file, in order; pure apart from the
    retraction records' provenance)."""
    counts: Counter = Counter()
    left: list[str] = []
    gone = retracts.retractions(rows)
    taken = {r["id"] for r in rows}
    out: list[Row] = []
    changed: set[str] = set()
    for r in rows:
        if retracts.is_migration(r):
            out.append(r)
            continue
        if retracts.is_retraction(r):
            # a retraction copies its target's point: the memory preset too (retractions
            # appended since 0.9 already carry it, from load's reading of the target)
            new, moved = legacy_memory(r)
            counts["M1_memory_retraction"] += moved
            if moved:
                changed.add(r["id"])
            out.append(new)
            continue
        new = _rewrite(r, ctx, counts, left)
        extra: Row | None = None
        if conventions.is_power(new) and conventions.power_source(new)[0] == "unstated":
            m = new["metrics"]
            power = {k: v for k, v in m.items() if k in POWER_METRICS + POWER_COMPANIONS}
            rest = {k: v for k, v in m.items() if k not in power}
            if new.get("workload") not in (None, ""):
                left.append(f"{r['id']}: power with workload {new['workload']!r} (not an "
                            "activity source; left as is)")
            elif not rest or r["id"] in gone:
                new = {**new, "workload": conventions.DEFAULT_ACTIVITY}
                counts["M5_power_workload_stamped"] += 1
            else:
                cid = _companion_id(new, taken)
                taken.add(cid)
                extra = {**new, "id": cid, "metrics": power,
                         "workload": conventions.DEFAULT_ACTIVITY,
                         "note": f"power of record {r['id']} (moved to its own record by the "
                                 "contracts 1.0 migration; the tool's default activity)"}
                new = {**new, "metrics": rest}
                counts["M5_power_split"] += 1
        if new != r:
            changed.add(r["id"])
        out.append(new)
        if extra is not None:
            out.append(extra)
            changed.add(extra["id"])
    # M9 keeps projection identity: two projections the old key told apart stay apart
    seen: dict[tuple, str] = {}
    after = {r["id"]: r for r in out}
    for a in rows:
        b = after[a["id"]]
        if b.get("link") == "projection" and not retracts.is_retraction(a) and \
                "projection_label" not in (a.get("tools") or {}):
            key = (results.projection_key(b), _point(b))
            old_label = _old_projection_label(a)
            if seen.setdefault(key, old_label) != old_label:
                left.append(f"{a['id']}: its stated label {stated_label(a)!r} no longer "
                            "tells it apart from another projection at its point")
    # M6, on the rewritten rows as the dossier read them
    live = results.active(out)
    sup = superseded(live)
    if sup:
        by_id = {r["id"]: r for r in out}
        for i, r in enumerate(out):
            arts = r.get("artifacts") or []
            moved = [f"record:{sup[a[7:]]}" if a.startswith("record:") and a[7:] in sup
                     else a for a in arts]
            if moved != arts and not retracts.is_retraction(r):
                out[i] = {**r, "artifacts": moved}
                changed.add(r["id"])
                counts["M6_citations_moved"] += sum(a != b for a, b in
                                                    zip(arts, moved, strict=True))
        for old, new_id in sup.items():
            out.append(retracts.retraction(
                by_id[old], f"retracted in the contracts 1.0 migration: an unlabelled record "
                f"superseded by the labelled re-run {new_id} (same measurement, same values)",
                ctx.where))
            counts["M6_superseded_retracted"] += 1
    return Plan(rows=out, changed=changed, counts=counts, left=left)


# ── findings, the gate ──────────────────────────────────────────────────────────────────


def findings(rows: Iterable[Row]) -> dict[str, int]:
    """Counts as ``asp results validate`` reports them (schema errors, records with
    convention warnings), plus memory-model results without a preset and unresolved
    retraction targets."""
    rows = list(rows)
    ids = {r.get("id") for r in rows}
    err = sum(bool(schema_problems(r)) for r in rows)
    mem = sum(conventions.on_memory_model(r) and not (r.get("params") or {}).get("memory")
              for r in rows)
    warn = sum(bool(conventions.problems(r)) for r in rows)
    dangling = sum(t not in ids for r in rows for t in retracts.retracted_by(r))
    return {"errors": err + dangling, "warnings": warn, "memory_unstated": mem}


def _readers() -> Any:
    """The pre-1.0 readers, frozen beside this script (``migrate_records_v1_readers``)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "migrate_records_v1_readers", Path(__file__).resolve().with_name(
            "migrate_records_v1_readers.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def legacy_view(rows: list[Row], ctx: Context) -> list[Row]:
    """The records as the pre-1.0 readers showed them (load's memory reading, active, the
    dossier's normalisation and superseded filter): the readers frozen as they were before
    their deletion (``migrate_records_v1_readers``), not this script's rules."""
    return _readers().view(rows, ctx.baseline, ctx.cells)


def _as_read(r: Row, clock: float | None, kind: str, *, workload: bool = True) -> tuple:
    """What a reader takes a record's point to be: link, tier, role, unit, variant,
    workload (unless ``workload`` is false), the clock, the kind, and the params without
    their clock keys."""
    params = {k: v for k, v in (r.get("params") or {}).items()
              if k not in ("clk_mhz", "CLK_MHZ")}
    return (r.get("link"), r.get("tier"), r.get("role"), r.get("unit"),
            r.get("variant", ""), r.get("workload", "") if workload else None, clock, kind,
            json.dumps(params, sort_keys=True))


def _unstated_power(r: Row) -> bool:
    return conventions.is_power(r) and conventions.power_source(r)[0] == "unstated"


def unchecked(rows: list[Row]) -> list[str]:
    """What the gate cannot check against the frozen readers: M5. The pre-1.0 readers read
    a power record without an activity source as "not stated", a class of its own; no
    reader stamped ``default-activity``, so the stamp (and the split) is the migration's
    own rule, compared with nothing (the gate leaves those records' workload out)."""
    n = sum(_unstated_power(r) for r in results.active(rows))
    return [f"M5: the workload of {n} power record(s) without an activity source is the "
            "migration's own rule (default-activity); no pre-1.0 reader read it so, so the "
            "gate does not check it"] if n else []


def shape(rows: Iterable[Row]) -> Counter:
    return Counter((r["link"], r["tier"], r["role"]) for r in rows)


def gate(pre: list[Row], post: list[Row], p: Plan, ctx: Context) -> list[str]:
    """Why the migrated file must not be written (empty: it may)."""
    out = []
    f = findings(post)
    if f["errors"] or f["warnings"] or f["memory_unstated"]:
        out.append(f"after migration: {f}")
    old = legacy_view(pre, ctx)
    if old is not None:
        readers = _readers()
        new = results.active(post)
        before = {x["id"] for x in pre}
        split = Counter((r["link"], r["tier"], r["role"]) for r in new if r["id"] not in before)
        want = shape(old) + split
        if shape(new) != want:
            diff = {k: (want.get(k, 0), shape(new).get(k, 0))
                    for k in set(want) | set(shape(new)) if want.get(k, 0) !=
                    shape(new).get(k, 0)}
            out.append(f"active (link, tier, role) counts differ from the legacy reading "
                       f"(expected, got): {diff}")
        old_ids, new_ids = {r["id"] for r in old}, {r["id"] for r in new}
        if old_ids - new_ids:
            out.append(f"{len(old_ids - new_ids)} record(s) active under the legacy reading "
                       "are not active after migration")
        made = {r["id"] for r in post} - before  # the companion records
        added = new_ids - old_ids - made
        if added:
            out.append(f"{len(added)} record(s) active after migration were not active "
                       "under the legacy reading")
        # record by record: the point each reader takes it to be (unit, role, tier,
        # params with the memory preset and the clock, kind) is the same
        by_new = {r["id"]: r for r in new}
        moved = [r["id"] for r in old if r["id"] in by_new and
                 _as_read(r, readers.clock_of(r), readers.kind_of(r),
                          workload=not _unstated_power(r)) !=
                 _as_read(by_new[r["id"]], results.clock_of(by_new[r["id"]]),
                          results.kind_of(by_new[r["id"]]), workload=not _unstated_power(r))]
        if moved:
            out.append(f"{len(moved)} record(s) read at another point than the legacy "
                       f"reading gave (first: {moved[0]})")
    return out


# ── files ───────────────────────────────────────────────────────────────────────────────


def _git(cwd: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                           timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def context(path: Path) -> tuple[Context, study_mod.Study | None]:
    """The readings' context of the records file ``path``: the enclosing study's
    ``[baseline] params`` and cell names (the replay library and the study's sidecars)."""
    try:
        st = study_mod.load(study_mod.find_root(path.parent))
    except study_mod.StudyError:
        st = None
    names: set[str] = set()
    try:
        from agentsparse.harness import cells

        names.update(cells.names())
    except Exception:  # noqa: BLE001 (without the harness, library cells are not named)
        pass
    if st is not None:
        names |= _sidecar_names(st.root)
    return Context(baseline=dict(st.baseline_params) if st else {}, cells=names,
                   where=path.parent), st


def _sidecar_names(root: Path) -> set[str]:
    import tomllib

    out: set[str] = set()
    for p in root.rglob("*.toml"):
        rel = p.relative_to(root).parts
        if p.name == "study.toml" or any(x in ("build", ".git") or x.startswith(".")
                                         for x in rel[:-1]):
            continue
        try:
            d = tomllib.loads(p.read_text())
        except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError):
            continue
        if isinstance(d.get("name"), str) and "op" in d and "twin" in d:
            out.add(d["name"])
    return out


def sidecar_twins(root: Path) -> list[tuple[str, str, str]]:
    """M10, reported only: ``(sidecar, file twin, dotted twin)`` of every cell sidecar in
    the study at ``root`` whose twin is a ``file.py:function`` path."""
    out = []
    try:
        from agentsparse.harness import cells
    except ImportError:
        return out
    for p in sorted(root.rglob("*.toml")):
        if any(x in ("build", ".git") for x in p.relative_to(root).parts):
            continue
        try:
            c = cells.load(p)
        except Exception:  # noqa: BLE001 (not a cell sidecar)
            continue
        if c.twin_ref.rpartition(":")[0].endswith(".py"):
            out.append((str(p.relative_to(root)), c.twin_ref, cells.twin_import(c)[0]))
    return out


def migration_record(rows: list[Row], st: study_mod.Study | None, path: Path,
                     pre: Path, digest: str, p: Plan) -> Row:
    """Line 1 of the migrated file: provenance, not evidence (kind ``migration``)."""
    first = next((r for r in rows if not retracts.is_migration(r)), {})
    counts = ", ".join(f"{k}={v}" for k, v in sorted(p.counts.items()) if v)
    script_commit = _git(Path(__file__).resolve().parent, "rev-parse", "--short", "HEAD")
    now = datetime.now().astimezone()
    rec: Row = {
        "schema": 1,
        "id": f"{now:%Y%m%dT%H%M%S}-{hashlib.sha256(digest.encode()).hexdigest()[:6]}",
        "ts": now.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "study": st.name if st else first.get("study", "records"),
        "visibility": st.visibility if st else first.get("visibility", "open"),
        "unit": st.top if st else first.get("unit", "records"),
        "role": "candidate",
        "params": {},
        "harness": str(st.harness.get("name", "none")) if st else first.get("harness", "none"),
        "link": "function",
        "tier": "model",
        "estimated": True,
        "ok": True,
        "metrics": {},
        "tools": {"migration": VERSION, "script": SCRIPT,
                  "script_commit": script_commit or "unknown", "agentsparse": __version__},
        "source": results.source(path.parent),
        "artifacts": [f"{retracts.MIGRATES}{pre.name}:{digest}"],
        "note": f"contracts {VERSION} one-time record migration of {len(rows)} line(s): "
                f"{counts or 'nothing to rewrite'}; the original is {pre.name} beside this "
                "file",
    }
    return results.validate(rec)


def is_migrated(rows: list[Row]) -> bool:
    return bool(rows) and retracts.is_migration(rows[0]) and \
        (rows[0].get("tools") or {}).get("migration") == VERSION


def _dump(r: Row) -> str:
    return json.dumps(r, separators=(",", ":"), sort_keys=False)


def migrate(target: str | Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Migrate one records file (or a study directory's). Returns the summary."""
    path = results.records_path(target)
    out: dict[str, Any] = {"file": str(path), "written": False}
    if not path.is_file():
        return {**out, "status": "no records"}
    pre = path.with_name(path.name.removesuffix(".jsonl") + PRE_SUFFIX)
    stop = results.records.interrupted(path)
    if stop:  # a rewrite was killed: the file may be short; nothing is read from it
        return {**out, "status": f"refused: {stop}"}
    # the lock results.append takes (a file replaced while waiting is opened again)
    with contextlib.nullcontext() if dry_run else results.records.locked(path) as fd:
        raw = path.read_bytes()
        texts = [t for t in raw.decode().splitlines() if t.strip()]
        rows = [json.loads(t) for t in texts]
        if is_migrated(rows):
            return {**out, "status": "already migrated", "lines": len(rows)}
        count = Counter(r["id"] for r in rows)
        twice = sorted(i for i, n in count.items() if n > 1)
        if twice:  # a line is kept by its id: two records of one id cannot both be kept
            return {**out, "status": f"refused: {len(twice)} id(s) appear twice (first: "
                    f"{twice[0]}); `asp results validate` lists them"}
        if pre.exists():
            return {**out, "status": f"refused: {pre.name} exists but the file is not "
                    "migrated (restore it or remove the copy)"}
        ctx, st = context(path)
        p = plan(rows, ctx)
        digest = hashlib.sha256(raw).hexdigest()
        head = migration_record(rows, st, path, pre, digest, p)
        post = [head, *p.rows]
        by_text = dict(zip([r["id"] for r in rows], texts, strict=True))
        lines = [_dump(head)] + [by_text[r["id"]] if r["id"] in by_text and
                                 r["id"] not in p.changed else _dump(r) for r in p.rows]
        why = gate(rows, post, p, ctx)
        out.update(
            status="gate failed" if why else ("dry run" if dry_run else "migrated"),
            lines_before=len(rows), lines_after=len(post),
            active_before=len(results.active(rows)), active_after=len(results.active(post)),
            before=findings(rows), after=findings(post), rules=dict(sorted(p.counts.items())),
            left=p.left, gate=why, unchecked=unchecked(rows), sha256=digest, preserved=str(pre),
            sidecars=[list(s) for s in sidecar_twins(st.root)] if st else [])
        if why or dry_run:
            return out
        shutil.copy2(path, pre)
        with pre.open("rb") as fh:
            os.fsync(fh.fileno())
        if hashlib.sha256(pre.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"{pre}: copy does not match the original")
        data = ("\n".join(lines) + "\n").encode()
        # in place under the lock, after the flushed copy of the whole original exists
        # beside it: a writer waiting for the lock (of any framework: an older one opens
        # the path once) then appends after the migrated lines (results.records.rewrite)
        results.records.rewrite(fd, data, pre, path, made=(pre,),
                                command=f"python {SCRIPT} {target}")
        out["written"] = True
        return out


def _row(s: dict[str, Any]) -> str:
    if "lines_before" not in s:
        return f"{s['file']}: {s['status']}"
    b, a = s["before"], s["after"]
    rules = ", ".join(f"{k}={v}" for k, v in s["rules"].items()) or "-"
    text = (f"{s['file']}: {s['status']}\n"
            f"  lines {s['lines_before']} -> {s['lines_after']}, active "
            f"{s['active_before']} -> {s['active_after']}\n"
            f"  errors {b['errors']} -> {a['errors']}, warnings {b['warnings']} -> "
            f"{a['warnings']}, memory unstated {b['memory_unstated']} -> "
            f"{a['memory_unstated']}\n  rules: {rules}")
    for why in s["gate"]:
        text += f"\n  GATE: {why}"
    for why in s.get("unchecked", []):
        text += f"\n  NOT CHECKED: {why}"
    for item in s["left"]:
        text += f"\n  left: {item}"
    if s["sidecars"]:
        text += (f"\n  M10: {len(s['sidecars'])} sidecar(s) with a file.py twin (not "
                 "rewritten; change their generator):")
        text += "".join(f"\n    {a}: {b} -> {c}" for a, b, c in s["sidecars"])
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("targets", nargs="+", help="study directory or records .jsonl file")
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing")
    ap.add_argument("--json", action="store_true", help="one JSON summary per target")
    args = ap.parse_args(argv)
    bad = 0
    for t in args.targets:
        s = migrate(t, dry_run=args.dry_run)
        bad += s["status"].startswith(("gate failed", "refused"))
        print(json.dumps(s) if args.json else _row(s))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
