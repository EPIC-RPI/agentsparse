"""The study's records as the dossier reads them.

- **Latest per point.** A design point is (unit, variant, role, harness, workload, params,
  and for projection records the projection: model, upstream model and stated inputs,
  :func:`agentsparse.results.projection_key`). Re-runs of a point are counted, and
  whether their values agreed is reported; the table shows the latest. Two projections
  of one point with different stated inputs are two points, both shown.
- **Mutation records** (``mutants_total``) are evidence about the testbench, not runs of
  the design: :func:`is_mutation` keeps them out of the generic tables and out of the
  failed runs (docs/contracts/results.md, "Kinds and the clock").
- **Tool-generic notes.** A record note may quote a tool's general calibration, with
  numbers from other designs (:data:`GENERIC_NOTES`); the dossier names such text as
  tool-generic instead of quoting it as if it were about the study.
- **Short ids.** Records are cited by the hex suffix of their id when that is unique in the
  study, by the full id otherwise.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from agentsparse import results
from agentsparse.project.tiers import rank, when

Row = dict[str, Any]

# Contract metric names, in the order tables show them; others follow alphabetically.
METRIC_ORDER = (
    "bit_exact", "vectors", "tests", "passed", "mutants_killed", "mutants_total",
    "cycles_per_elem", "latency_cycles", "cycles",
    "port_efficiency", "gbps", "time_us", "bytes_read", "requests", "beats_per_request",
    "lut", "ff", "dsp", "bram_tiles", "uram", "lut_as_memory", "wns_ns", "wns_ps",
    "fmax_mhz", "area_um2", "cells", "power_dyn_w", "power_leak_w",
    "ppl", "accuracy", "density",
    "speedup", "end_to_end_speedup", "time_saved", "overhead", "delta_overhead",
)

# Metrics whose ratio between two tiers is meaningful (tier fidelity).
FIDELITY_METRICS = (
    "lut", "ff", "dsp", "bram_tiles", "uram", "wns_ns", "wns_ps", "fmax_mhz", "area_um2",
    "cells", "power_dyn_w", "power_leak_w", "cycles", "latency_cycles", "cycles_per_elem",
    "bytes_read", "requests", "beats_per_request", "port_efficiency", "gbps", "time_us",
    "ppl", "accuracy",
)


def metric_sort_key(name: str) -> tuple[int, str]:
    try:
        return (METRIC_ORDER.index(name), name)
    except ValueError:
        return (len(METRIC_ORDER), name)


def cell_sidecars(root: Any) -> dict[str, dict[str, Any]]:
    """The study's cell sidecars (a ``.toml`` with ``name``, ``op`` and ``twin``; build
    directories skipped): name -> its ``[params]`` (empty when it states none). A
    per-variant cell states its point there (``K = 4``), which its records may not
    carry; the brief reads a record's point through it."""
    from agentsparse.harness.cells import sidecars

    out: dict[str, dict[str, Any]] = {}
    for _, d in sidecars(root):  # the one sidecar finder
        params = d.get("params")
        out[d["name"]] = dict(params) if isinstance(params, dict) else {}
    return out


def short_ids(rows: Iterable[Row]) -> dict[str, str]:
    ids = [r["id"] for r in rows]
    suffix = [i.rsplit("-", 1)[-1] for i in ids]
    counts: dict[str, int] = {}
    for s in suffix:
        counts[s] = counts.get(s, 0) + 1
    return {i: (s if counts[s] == 1 else i) for i, s in zip(ids, suffix, strict=True)}


def model_of(rec: Row) -> str:
    return rec.get("tools", {}).get("projection", "") if rec.get("link") == "projection" else ""


def point_key(rec: Row) -> tuple:
    """The design point of a record (``results.point_key``: with the clock and the kind,
    so a clock search or a mutation run never becomes "the latest" of a measurement)."""
    return results.point_key(rec)


def stated_label(rec: Row) -> str:
    """How a projection record's stated inputs read in a table (``tools.projection_label``)."""
    return str((rec.get("tools") or {}).get("projection_label", ""))


def is_mutation(rec: Row) -> bool:
    """A mutation-testing record (``asp mutate``): evidence about the testbench."""
    return "mutants_total" in rec.get("metrics", {})


MUTATED = "mutated"  # params key of a mutation record: the module mutated, or "all"
ALL_MODULES = "all"
UNKNOWN_MODULE = "?"  # a record from before the module was recorded, its note silent
_PER_FILE = re.compile(r"benches per mutated file: (.*?)(?:; survived: |$)")
_FILE = re.compile(r"(?:^|; )(\S+?\.s?v): ")


def mutated_module(rec: Row) -> str:
    """The module a mutation record's mutants were planted in (``asp mutate --module M``),
    or :data:`ALL_MODULES` for a run over every module (results.md, "Kinds and the clock").
    Records since 2026-11-27 say it in ``params.mutated``; an earlier one is read from its
    note's "benches per mutated file" (one file: that module; several: every module), and
    one whose note does not list the files is :data:`UNKNOWN_MODULE`."""
    p = (rec.get("params") or {}).get(MUTATED)
    if isinstance(p, str) and p:
        return p
    m = _PER_FILE.search(str(rec.get("note") or ""))
    if not m:
        return UNKNOWN_MODULE
    stems = sorted({f.rsplit("/", 1)[-1].rsplit(".", 1)[0] for f in _FILE.findall(m.group(1))})
    return stems[0] if len(stems) == 1 else ALL_MODULES if stems else UNKNOWN_MODULE


_SURVIVED = re.compile(r"(?:^|; )survived: (.*)$", re.S)
_SAMPLED = re.compile(r"(\d+) of (\d+) mutants sampled")


def mutation_survivors(rec: Row) -> list[str]:
    """The survivors a mutation record lists (its note's ``survived: a | b``), each as
    ``asp mutate`` describes a mutant (``hw/rtl/x.sv:84 [rel] `>=` -> `>```)."""
    m = _SURVIVED.search(str(rec.get("note") or ""))
    return [x.strip() for x in m.group(1).split(" | ") if x.strip()] if m else []


def mutation_sample(rec: Row) -> tuple[int, int] | None:
    """(mutants run, mutants possible) as the note says (``12 of 21 mutants sampled``)."""
    m = _SAMPLED.search(str(rec.get("note") or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def survivor_site(desc: str) -> str:
    """A survivor's place, ``hw/rtl/x.sv:84`` (what a decisions.md line names)."""
    return desc.split(" ", 1)[0]


def mutants_listed(root: Any, r: Row) -> dict[str, str] | None:
    """``{description: status}`` of every mutant a record ran, from the record's own
    list: the mutants.json its artifact names whose sha256 is the record's
    ``tools.mutants_sha256``; None when the record names no digest (one written before
    2026-11-27, whose artifact was the shared file every run rewrites) or the list is not
    here or is another run's."""
    import hashlib
    import json
    from pathlib import Path

    from agentsparse.study import build_root

    want = str((r.get("tools") or {}).get("mutants_sha256") or "")
    if not want:
        return None
    for a in r.get("artifacts") or []:
        a = str(a)
        base = (build_root(Path(root)) / a[len("build/"):] if a.startswith("build/")
                else Path(root) / a)
        try:
            data = (base / "mutants.json").read_bytes()
            if hashlib.sha256(data).hexdigest() != want:
                continue
            rows = json.loads(data)
        except (OSError, ValueError):
            continue
        out = {}
        for m in rows if isinstance(rows, list) else []:
            if isinstance(m, dict) and {"file", "line", "op"} <= set(m):
                out[f"{m['file']}:{m['line']} [{m['op']}] `{m.get('original')}` -> "
                    f"`{m.get('replacement')}`"] = str(m.get("status"))
        return out
    return None


def fresh_survivors(root: Any, fresh: list[Row]) -> tuple[list[str], list[str]]:
    """The survivors of a module's fresh mutation records, in order, and the records they
    come from: each record adds its survivors (and, as survivors with no site, those it
    counts but does not name), and a later record's own list (:func:`mutants_listed`)
    removes those it shows killed or equivalent. Mutants are told apart by their
    description (file, line, operator, change)."""
    out: dict[str, str] = {}
    for r in fresh:
        listed = mutants_listed(root, r)
        if listed:
            for desc, status in listed.items():
                if status in ("killed", "equivalent"):
                    out.pop(desc, None)
        named = mutation_survivors(r)
        for desc in named:
            out[desc] = r["id"]
        m = (r.get("metrics") or {}).get("mutants_survived")
        n = int((m.get("value") if isinstance(m, dict) else m) or 0)
        for i in range(len(named), n):
            out[f"{r['id']}: survivor {i + 1} (not named in the record)"] = r["id"]
    return list(out), list(dict.fromkeys(out.values()))


def mutation_rows(done: list[Row], check: Any, root: Any) -> list[tuple]:
    """The dossier's mutation rows (``Builder.mutation_table``; ``kernel.units`` judges a
    unit study at its pin with it): one per point and mutated module, and one per record
    whose module was not recorded, ordered as the table; each ``(module, its records by
    time, the fresh ones (``check``: a staleness checker), their survivors, the records
    those come from)``. ``root``: the study whose build directory holds the runs' mutant
    lists (:func:`fresh_survivors`)."""
    groups: dict[tuple, list[Row]] = {}
    for r in done:
        module = mutated_module(r)
        bare = {**r, "params": {k: v for k, v in (r.get("params") or {}).items()
                                if k != MUTATED}}
        # a record with no module recorded has nothing to be latest against: its own row
        key = (point_key(bare), module, r["id"] if module == UNKNOWN_MODULE else "")
        groups.setdefault(key, []).append(r)
    out = []
    for (_key, module, _rid), recs in sorted(
            groups.items(), key=lambda kv: (kv[0][1] == UNKNOWN_MODULE,
                                            kv[0][1] == ALL_MODULES, kv[0][1], kv[0][2])):
        recs.sort(key=when)
        fresh = [x for x in recs if not check.check(x).stale]
        out.append((module, recs, fresh, *fresh_survivors(root, fresh)))
    return out


def mutated_files(rec: Row) -> list[str] | None:
    """The source files a mutation record's mutants were planted in, when its note lists
    them ("benches per mutated file"); ``None`` when it does not say."""
    m = _PER_FILE.search(str(rec.get("note") or ""))
    return sorted(set(_FILE.findall(m.group(1)))) if m else None


# A survivor's state as decisions.md records it, one line per survivor (docs/
# verification.md, "Survivors in decisions.md"): ``survivor hw/rtl/x.sv:84 [rel] `>=` ->
# `>`: justified: <reason>`` (harmless) or ``...: open: <the bench gap>``. The mutant's
# change after the site keeps two mutants of one line apart; the plain ``file:line`` form
# holds only when exactly one survivor sits at that line. The state word follows the site;
# prose is never read for it.
SURVIVOR_LINE = re.compile(
    r"(?im)^[ \t]*[-*]?[ \t]*survivor[ \t]+`?([\w./-]+\.s?v:\d+)`?"
    r"(?:[ \t]+(\[\w+\][ \t]+`[^`\n]*`[ \t]*->[ \t]*`[^`\n]*`))?"
    r"[ \t]*:[ \t]*(justified|open)\b[ \t]*[:,;-]?[ \t]*(.*)$")


def _change(desc: str) -> str:
    """A survivor's change, ``[rel] `>=` -> `>```, spaces normalised."""
    rest = desc.split(" ", 1)[1] if " " in desc else ""
    return " ".join(rest.split())


def _site_holds(root: Any, desc: str) -> bool:
    """The survivor's line in the study's source still holds the text the mutant changed
    (the file was not edited under it since)."""
    from pathlib import Path

    site, change = survivor_site(desc), _change(desc)
    path, _, line = site.rpartition(":")
    m = re.search(r"`([^`]*)`", change)
    try:
        text = (Path(root) / path).read_text(errors="replace").splitlines()[int(line) - 1]
    except (OSError, ValueError, IndexError):
        return False
    return m is None or m.group(1) in text


def survivor_states(text: str, survivors: Iterable[str], root: Any = None) -> dict[str, str]:
    """``{survivor: "justified" | "open"}`` for the survivors decisions.md's survivor lines
    name (the last line for a survivor wins: the file is append-only). A line names a
    survivor by its site and change, or by its site alone when it is the only survivor
    there; ``justified`` needs its reason; with ``root``, a survivor whose line in the
    source no longer holds the changed text takes no state (the file changed under it).
    2026-11-27: before, a site alone named every mutant of the line, a new survivor at an
    old line number took the old state, and a bare ``justified`` counted."""
    from collections import Counter

    survivors = list(survivors)
    at = Counter(survivor_site(x) for x in survivors)
    out: dict[str, str] = {}
    for m in SURVIVOR_LINE.finditer(text or ""):
        site, change, state, reason = m.group(1), m.group(2), m.group(3).lower(), m.group(4)
        if state == "justified" and not reason.strip():
            continue
        for x in survivors:
            if survivor_site(x) != site:
                continue
            if change and _change(x) != " ".join(change.split()):
                continue
            if not change and at[site] != 1:
                continue
            if root is not None and not _site_holds(root, x):
                continue
            out[x] = state
    return out


def mutated_label(module: str) -> str:
    """How a table names :func:`mutated_module`'s value."""
    return {ALL_MODULES: "all modules", UNKNOWN_MODULE: "module not recorded"}.get(module,
                                                                                    module)


#: the ``harness`` of a card run of another design (``asp xclbin run``)
FOREIGN = "foreign"


def is_foreign(rec: Row) -> bool:
    """A card run of a design that is not the study's (``asp xclbin run``,
    ``harness = foreign``): its own table, no part in the study's evidence."""
    return rec.get("harness") == FOREIGN


#: the ``tools`` marker of a sequencer program run's record (``bridge.program_run``)
PROGRAM_RUN = "program_run"


def is_program_run(rec: Row) -> bool:
    """A record of a sequencer program run (``asp seq record``, ``bridge.program_run``):
    evidence about the call path (calls, gaps, hashes, outputs of a whole program), not a
    point of the design; its own table (results.md, "Program runs")."""
    return str((rec.get("tools") or {}).get(PROGRAM_RUN, "")) == "1"


#: the ``tools`` marker of a scenario run's record (``bridge.scenario``)
SCENARIO_RUN = "scenario_run"


def is_scenario_run(rec: Row) -> bool:
    """A record of a scenario run (``bridge.scenario``: ordered calls of a kernel's units
    over shared images, each judged): evidence about a sequence of calls, not a point of
    the design; its own table (results.md, "Scenario runs")."""
    return str((rec.get("tools") or {}).get(SCENARIO_RUN, "")) == "1"


#: the ``tools`` marker of a system check's record (``bridge.system.record``)
SYSTEM_CHECK = "system_check"


def is_system_check(rec: Row) -> bool:
    """A record of a system check (``asp bridge system check``: a whole kernel's per-step
    state against its emulator): evidence about a run of the kernel, not a point of the
    design; its own table (a proposal for the results contract, not adopted:
    docs/system-check.md, "Proposal for the results contract")."""
    return str((rec.get("tools") or {}).get(SYSTEM_CHECK, "")) == "1"


def is_call_path_run(rec: Row) -> bool:
    """A sequencer program run, a scenario run or a system check: left out of every
    table, answer, check and repeat check but their own (the dossier's "Sequencer program
    runs", "Scenario runs" and "System checks")."""
    return is_program_run(rec) or is_scenario_run(rec) or is_system_check(rec)


# Text that tools put in record notes about the tool in general, quoting numbers measured
# on other designs: (pattern, what the dossier says instead).
GENERIC_NOTES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"yosys synth_xilinx vs Vivado.*", re.S),
     "[tool-generic calibration note on yosys against Vivado, measured on other designs; "
     "not about this study: its own ratio is in the tier fidelity section]"),
)


def study_note(note: str) -> str:
    """``note`` with tool-generic text replaced by a pointer that says what it is."""
    for pattern, replacement in GENERIC_NOTES:
        note = pattern.sub(replacement, note)
    return note


def same_values(recs: list[Row]) -> list[str]:
    """Metrics whose value differs between the records (empty when all agree)."""
    names = sorted({m for r in recs for m in r.get("metrics", {})})
    differ = []
    for m in names:
        vals = {json.dumps(r.get("metrics", {}).get(m, {}).get("value")) for r in recs}
        if len(vals) > 1:
            differ.append(m)
    return differ


# Workload names that are synthetic operand distributions rather than captured data.
UNIFORM_WORKLOAD = re.compile(r"^(uniform|exhaustive|random|synthetic)", re.I)

# Scopes in the order tables show them (others follow alphabetically, unscoped last).
SCOPE_ORDER = ("cell", "datapath", "core")


def scope_of(rec: Row) -> str:
    """The record's ``params.SCOPE`` (the replay harness writes cell, datapath, core), or
    "" when it has none."""
    v = rec.get("params", {}).get("SCOPE")
    return "" if v is None else str(v)


def workload_class(rec: Row) -> str:
    """``uniform`` for a synthetic operand distribution (a workload named ``uniform-*``,
    ``exhaustive*``, ``random*`` or ``synthetic*``), ``activity`` for a power record's
    activity source (``default-activity``, ``rtl:<vectors>``, ``gate:<vectors>``;
    results.md), ``captured`` for any other named workload (a capture), "" when the record
    names none."""
    w = rec.get("workload") or ""
    if not w:
        return ""
    if results.conventions.is_power(rec) and \
            results.conventions.power_source(rec)[0] != "unstated":
        return "activity"
    return "uniform" if UNIFORM_WORKLOAD.match(w) else "captured"


# The order power numbers are preferred in when several activity sources exist at one
# point: gate-level simulation of the netlist (every net), then RTL simulation mapped onto
# the netlist, then the tool's default activity.
ACTIVITY_PREFERENCE = ("gate", "rtl", "default")
ACTIVITY_TEXT = {"gate": "gate-level simulation", "rtl": "RTL simulation",
                 "default": "default activity (not simulated)"}


ACTIVITY_SHORT = {"gate": "gate-level activity", "rtl": "RTL-annotated activity",
                  "default": "default activity"}


def activity_short(rec: Row) -> str:
    """The activity source of a power record in two or three words."""
    return ACTIVITY_SHORT[results.conventions.power_source(rec)[0]]


def activity_text(rec: Row) -> str:
    """How a power record's activity reads: its source, vector set and coverage."""
    src, vectors = results.conventions.power_source(rec)
    text = ACTIVITY_TEXT[src] + (f", vectors `{vectors}`" if vectors else "")
    cov = rec.get("metrics", {}).get("activity_coverage", {}).get("value")
    if isinstance(cov, int | float):
        text += f", coverage {cov:.2f}"
    return text


def prefer_activity(rows: list[Row]) -> list[Row]:
    """Power records reduced to one per design point (the point without its workload,
    numeric parameters compared as numbers: 300 and 300.0 are one point): the best
    activity source (:data:`ACTIVITY_PREFERENCE`), and among records of one source the
    latest (timestamp, then file order, as ``results.latest``); other records pass
    through."""
    best: dict[tuple, tuple[tuple, Row]] = {}
    out: list[Row] = []
    for i, r in enumerate(rows):
        if not results.conventions.is_power(r):
            out.append(r)
            continue
        key = (r["unit"], r.get("variant", ""), r["role"], r["harness"],
               results.query._params_key(r))
        rank_ = (-ACTIVITY_PREFERENCE.index(results.conventions.power_source(r)[0]),
                 results.query._when(r), i)
        if key not in best or rank_ > best[key][0]:
            best[key] = (rank_, r)
    return out + [r for _, r in best.values()]


def spot_of(rec: Row) -> str:
    """The landing spot a projection record was priced at (``tools.spot_ref``), or ""."""
    if rec.get("link") != "projection":
        return ""
    tools = rec.get("tools", {})
    return str(tools.get("spot_ref") or tools.get("spot") or "")


def scope_sort_key(scope: str, wclass: str) -> tuple:
    rank_ = SCOPE_ORDER.index(scope) if scope in SCOPE_ORDER else len(SCOPE_ORDER) + (
        1 if not scope else 0)
    return (rank_, scope, ("uniform", "captured", "activity", "").index(wclass))


def scope_text(scope: str, wclass: str) -> str:
    """How a (scope, workload class) pair is named; "" when both are unknown."""
    bits = [f"scope `{scope}`" if scope else ""]
    bits.append({"uniform": "uniform operands", "captured": "captured workload",
                 "activity": "power by activity source"}.get(wclass, ""))
    return ", ".join(b for b in bits if b)


@dataclass
class Group:
    """Records of one link at one tier, estimated flag and projection model, and one
    scope (``params.SCOPE``) and workload class (:func:`workload_class`): numbers of a
    cell and of a core, or on uniform and on captured operands, never share a table."""

    link: str
    tier: str
    estimated: bool
    model: str
    scope: str = ""
    wclass: str = ""
    spot: str = ""  # the landing spot of a projection group (tools.spot_ref), or ""
    latest: list[Row] = field(default_factory=list)  # latest ok record per point
    runs: dict[str, list[Row]] = field(default_factory=dict)  # latest id -> all ok runs
    all_ok: list[Row] = field(default_factory=list)


def groups(rows: list[Row], link: str) -> list[Group]:
    """Groups of ``ok`` records of ``link``, best tier first."""
    found: dict[tuple, Group] = {}
    for r in rows:
        if r["link"] != link or not r["ok"]:
            continue
        key = (r["tier"], bool(r["estimated"]), model_of(r), scope_of(r), workload_class(r),
               spot_of(r))
        g = found.setdefault(key, Group(link, *key))
        g.all_ok.append(r)
    for g in found.values():
        by_point: dict[tuple, list[Row]] = {}
        for r in g.all_ok:
            by_point.setdefault(point_key(r), []).append(r)
        for recs in by_point.values():
            recs.sort(key=when)
            g.latest.append(recs[-1])
            g.runs[recs[-1]["id"]] = recs
    return sorted(found.values(), key=lambda g: (-rank(g.tier), g.estimated, g.model,
                                                 scope_sort_key(g.scope, g.wclass), g.spot))


def fmt(v: Any) -> str:
    """A metric or parameter value for a table cell."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return str(v)
        if v == int(v) and abs(v) < 1e15:
            return str(int(v))
        return f"{v:.4g}"
    if v is None:
        return ""
    if isinstance(v, list | dict):
        return json.dumps(v)
    return str(v)


def param_text(v: Any) -> str:
    """A parameter value for prose: the injector's ``engine`` table (``backend``,
    ``unit``, ``options.xclbin``) as where the frames were computed, the backend and the
    bitstream's build directory (``engine = card opk3``), not its JSON with paths; any other
    value as :func:`fmt` gives it."""
    if isinstance(v, dict) and isinstance(v.get("backend"), str):
        opts = v.get("options") if isinstance(v.get("options"), dict) else {}
        x = str(opts.get("xclbin") or "")
        name = x.rstrip("/").rsplit("/", 2)[-2] if x.count("/") >= 1 else x
        return f"{v['backend']}" + (f" {name}" if name else "")
    return fmt(v)


STALL_HARNESS = "stall"  # harness.stall.step.HARNESS, the stall step's records


def latest_failed_stall(rows: list[Row]) -> set[str]:
    """Ids of the stall checks (harness ``stall``) that are the latest stall run of their
    point and failed: the point's answer is that run, whatever an earlier run said."""
    latest: dict[tuple, Row] = {}
    for r in sorted((r for r in rows if r.get("harness") == STALL_HARNESS), key=when):
        latest[point_key(r)] = r
    return {r["id"] for r in latest.values() if not r.get("ok")}


def ran_other_design(rec: Row) -> bool:
    """An engine run of a unit that differs from the study's design (another revision,
    bitstream or clone: ``tools.unit_matches_study = false: ...``,
    ``bridge.engine_run.study_match``), or whose match could not be established
    (``unknown: ...``: no ``build.json`` beside the bitstream, the unit study moved): no
    check, cell or summary of the current design."""
    return str((rec.get("tools") or {}).get("unit_matches_study", "")).startswith(
        ("false", "unknown"))


def unit_match_text(rec: Row) -> str:
    """How an engine run of another (or an untold) revision differs, for a reader: ``differs
    from this study first at `<file>`'' or ``whether it is this study's design is not
    known (<why>)''; empty for a match."""
    um = str((rec.get("tools") or {}).get("unit_matches_study", ""))
    if um.startswith("false"):
        diff = um.removeprefix("false").lstrip(":").strip()
        return f"differs from this study first at `{diff}`" if diff else \
            "differs from this study's design"
    if um.startswith("unknown"):
        why = um.removeprefix("unknown").lstrip(":").strip()
        return "whether it is this study's design is not known" + (f" ({why})" if why
                                                                   else "")
    return ""


def is_dirty(r: Row) -> bool:
    """``r`` was produced from a modified working tree: the study's (``source.dirty``),
    the unit study's of an engine run (``tools.unit_study_dirty``) or the injector's that
    evaluated it (``tools.injector_dirty``): what ran is not a commit anyone can check
    out."""
    t = r.get("tools") or {}
    return bool((r.get("source") or {}).get("dirty")) or any(
        str(t.get(k, "")).lower() == "true" for k in ("unit_study_dirty", "injector_dirty"))


def dirtiness_unknown(r: Row) -> bool:
    """``r`` names its commit but not whether the tree was clean (``source.dirty`` null:
    an import whose document names the study commit and not its dirtiness): neither clean
    nor dirty; the record health counts it ("dirtiness unknown")."""
    src = r.get("source") or {}
    return src.get("commit") is not None and src.get("dirty") is None


def identity_unverified(rec: Row) -> bool:
    """A card run whose record does not establish what ran on the card
    (``results.card_identity.verified``: ``identity_verified = false``, a card check
    ``MISMATCH``, an unreadable or replaced bitstream, a simulator backend, and a card run
    with no ``xclbin_sha256`` written since the identity cutoff:
    ``results.card_identity.record_verified``): no cell, check or summary of the design.
    An older card run without the digest stays evidence (the health line counts it)."""
    from agentsparse.results import card_identity

    return not card_identity.record_verified(rec)


def fmt_ratio(v: float | None) -> str:
    return "" if v is None else f"×{v:.3g}"


def unit_label(name: str, unit: str) -> str:
    """Column header: the metric name, with its unit unless the name already says it."""
    if unit in ("count", "bool", "1", "") or name.endswith(("_ns", "_ps", "_us", "_mhz",
                                                               "_um2", "_w")):
        return name
    if name in ("cycles_per_elem", "port_efficiency") or (unit == "cycles" and "cycles" in name):
        return name
    return f"{name} ({unit})"


def latest_ts(rows: list[Row]) -> str:
    return max(rows, key=when)["ts"] if rows else ""


# --- which records answer a plan entry ----------------------------------------------------


def where_ok(rec: Row, where: dict[str, list[Any]] | None) -> bool:
    """``rec`` is at one of the evidence plan's points (every named parameter matches)."""
    params = rec.get("params", {})
    return all(k in params and params[k] in vals for k, vals in (where or {}).items())


def answers_group(g: Group, where: dict[str, list[Any]], metrics: list[str]) -> bool:
    """Group ``g`` has a value of one of ``metrics`` at one of the ``where`` points."""
    return any(results.value(r, m) is not None for r in g.latest if where_ok(r, where)
               for m in metrics)


@dataclass
class Answer:
    """The records that answer one evidence-plan entry, as the dossier's verdict reads them
    (:func:`answer`). ``status``: ``none`` (no group carries the metrics), ``answered``
    (at the planned tier, or no tier was planned), ``above`` or ``below`` the planned
    tier. ``groups``: every group that carries the metrics, best tier first; ``chosen``:
    the one the answer is given at; ``same``: the groups at the chosen tier, estimate flag
    and model (one per scope, workload class or spot), whose latest records at the plan's
    points are ``records``. ``where`` is the plan's points actually applied
    (``unmatched`` holds the points it named when no record sits at them)."""

    link: str
    metrics: list[str]
    planned: str | None
    status: str = "none"
    groups: list[Group] = field(default_factory=list)
    chosen: Group | None = None
    same: list[Group] = field(default_factory=list)
    where: dict[str, list[Any]] = field(default_factory=dict)
    unmatched: dict[str, list[Any]] = field(default_factory=dict)

    @property
    def records(self) -> list[Row]:
        return [r for g in self.same for r in g.latest if where_ok(r, self.where)
                and any(results.value(r, m) is not None for m in self.metrics)]


def answer(rows: list[Row], link: str, metrics: list[str],
           where: dict[str, list[Any]] | None = None,
           planned: str | None = None) -> Answer:
    """Which records answer an evidence-plan entry (link, metrics, points, planned tier):
    the single rule the dossier's verdict uses, for any reader (``asp next``). ``rows`` are
    the active evidence records (as :class:`agentsparse.dossier.report.Builder` holds them
    in ``evidence``)."""
    where = dict(where or {})
    out = Answer(link, list(metrics), planned)
    gs = [g for g in groups(rows, link) if answers_group(g, where, metrics)]
    if where and not gs:
        out.unmatched, where = where, {}
        gs = [g for g in groups(rows, link) if answers_group(g, where, metrics)]
    out.where, out.groups = where, gs
    if not gs:
        return out
    at_plan = [g for g in gs if g.tier == planned]
    g = sorted(at_plan, key=lambda g: g.estimated)[0] if at_plan else gs[0]
    out.chosen = g
    if planned is None or rank(g.tier) == rank(planned):
        out.status = "answered"
    else:
        out.status = "above" if rank(g.tier) > rank(planned) else "below"
    out.same = [x for x in gs if (x.tier, x.estimated, x.model) == (g.tier, g.estimated,
                                                                     g.model)]
    return out
