"""Evidence on the structure: what the study's records say about each module.

Records are read as the dossier reads them (``results.active``: retracted records,
retractions and migration records dropped), and
a record shown is checked for staleness with the dossier's checker (what it consumed
changed since its commit). A record belongs to a module when its ``unit`` is the module's
name. Function evidence *of the module itself* is a hardware run: RTL or gate-level
simulation, an equivalence check, a card run, or mutation testing of its testbench. A
golden-model test checks the Python, not the hardware, and is shown but does not count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse import results

HW_FUNCTION_TIERS = ("sim_rtl", "sim_gate", "cosim", "sim_c", "fpga")
COST_METRICS = ("lut", "ff", "dsp", "bram_tiles", "area_um2", "fmax_mhz", "wns_ns", "wns_ps",
                "cells")
TIER_ORDER = ("model", "sim_c", "sim_rtl", "cosim", "sim_gate", "fpga", "est_fpga",
              "est_hls", "synth_fpga", "route_fpga", "synth_asic", "route_asic")


@dataclass
class Item:
    tier: str
    text: str
    rid: str  # short id
    full_id: str
    ok: bool
    stale: bool = False
    stale_why: str = ""
    elsewhere: str = ""  # "at K=8, N_IN=64" when not at the page's point
    estimated: bool = False
    variant: str = ""
    role: str = "candidate"
    via: str = ""  # the record names a cell variant of this module: how it was mapped
    gap: str = ""  # passed but not what it checks for: "not proven" (vacuity unchecked)


@dataclass
class ModEvidence:
    function: list[Item] = field(default_factory=list)
    cost: list[Item] = field(default_factory=list)
    records: int = 0

    @property
    def tested_alone(self) -> bool:
        return any(i.ok and i.tier in HW_FUNCTION_TIERS or i.tier == "mutation"
                   for i in self.function)

    @property
    def tested_fresh(self) -> bool:
        return any(i.ok and not i.stale and (i.tier in HW_FUNCTION_TIERS
                                             or i.tier == "mutation") for i in self.function)


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e5 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _metric(rec: dict[str, Any], name: str) -> Any:
    m = rec.get("metrics", {}).get(name)
    return m.get("value") if isinstance(m, dict) else m


def _function_text(rec: dict[str, Any]) -> tuple[str, str]:
    """(tier label, summary) of a function record."""
    if _metric(rec, "mutants_total") is not None:
        # the outcomes as counted, never "k of n killed": an equivalent mutant is no
        # testbench's miss, and n left out the invalid ones (before 2026-11-27 a run with
        # one kill and one proved equivalent read "1 of 2 mutants killed")
        parts = [f"{_fmt(_metric(rec, key) or 0)} {word}"
                 for key, word in (("mutants_killed", "killed"),
                                   ("mutants_survived", "survived"),
                                   ("mutants_equivalent", "equivalent"),
                                   ("mutants_invalid", "invalid"))
                 if key == "mutants_killed" or _metric(rec, key)]
        return "mutation", ", ".join(parts)
    verdict = results.query.formal_verdict(rec)
    if verdict is not None:  # a proof: its verdict, never its first metrics (asp prove)
        words = {"proven": "proven", "counterexample": "COUNTEREXAMPLE",
                 "unknown": "NOT PROVEN (no verdict: timed out or a cover not reached)",
                 "vacuity_unchecked": "NOT PROVEN (vacuity unchecked: assumptions and no "
                                      "cover)"}
        return rec["tier"], words[verdict] + (
            "" if results.query.passed(rec) or verdict != "counterexample" else " (failed)")
    bits = []
    be = _metric(rec, "bit_exact")
    if be is not None:
        bits.append("bit-exact" if be else "NOT bit-exact")
    tests, passed = _metric(rec, "tests"), _metric(rec, "passed")
    if tests is not None:
        bits.append(f"{_fmt(passed)}/{_fmt(tests)} tests" if passed is not None
                    else f"{_fmt(tests)} tests")
    vec = _metric(rec, "vectors")
    if vec is not None:
        bits.append(f"{_fmt(vec)} vectors")
    cyc = _metric(rec, "cycles")
    if cyc is not None:
        bits.append(f"{_fmt(cyc)} cycles")
    if not bits:
        bits = [f"{k} {_fmt(_metric(rec, k))}" for k in sorted(rec.get("metrics", {}))[:3]]
    return rec["tier"], ", ".join(bits) + ("" if results.query.passed(rec) else " (failed)")


def _cost_text(rec: dict[str, Any]) -> str:
    parts = []
    for k in COST_METRICS:
        v = _metric(rec, k)
        if v is not None:
            unit = (rec["metrics"][k].get("unit") if isinstance(rec["metrics"][k], dict)
                    else "")
            unit = "" if unit in ("count", None) else f" {unit}"
            parts.append(f"{k} {_fmt(v)}{unit}")
    if parts and rec.get("tier") in results.query.PORT_TIMED_TIERS:
        # the dossier's label: a WNS of untimed ports and of timed ones mean different things
        q = results.query
        parts[-1] += f" (ports {q.timing_text(q.port_delays(rec))})"
    return ", ".join(parts)


def _earlier_survivors(root: Path, grp: list[dict[str, Any]], pick: dict[str, Any],
                       checker: Any) -> str:
    """`` (+k survivor(s) in earlier runs)`` when the module's earlier fresh mutation runs
    hold survivors its latest run (the counts shown) does not: the dossier's union over the
    fresh runs, as a correction to the number on the line (2026-11-27)."""
    from agentsparse.dossier import evidence as dev

    order = {r["id"]: n for n, r in enumerate(grp)}
    fresh = sorted((r for r in grp if checker is None or not checker.check(r).stale),
                   key=lambda r: (r["ts"], order[r["id"]]))
    union, _ = dev.fresh_survivors(root, fresh)
    mine = set(dev.mutation_survivors(pick))
    extra = [x for x in union if x not in mine and not x.startswith(f"{pick['id']}:")]
    return f" (+{len(extra)} survivor(s) in earlier runs)" if extra else ""


def _at_point(rec: dict[str, Any], point: dict[str, Any]) -> list[str]:
    """Parameters where the record's point differs from the page's (empty: same point)."""
    out = []
    for k, v in sorted((rec.get("params") or {}).items()):
        if k in point and point[k] != v:
            out.append(f"{k}={v}")
    return out


def collect(root: Path, point: dict[str, Any], modules: set[str], *,
            check_stale: bool = True, aliases: dict[str, tuple[str, str]] | None = None,
            ) -> tuple[dict[str, ModEvidence], dict[str, Any]]:
    """Per-module evidence and ``{"records": n, "notes": [...], "short": {id: short}}``.
    ``aliases``: record unit -> (module, how) for units that name a cell variant of a
    module (``sidecar_aliases``)."""
    aliases = aliases or {}
    path = root / "results" / "records.jsonl"
    info: dict[str, Any] = {"records": 0, "notes": [], "short": {}, "rows": []}
    if not path.is_file():
        return {}, info
    from agentsparse.dossier import evidence as dev
    from agentsparse.dossier import staleness

    rows_all = results.load(path)
    active = results.active(rows_all)
    # card runs of other designs (`asp xclbin run`, harness foreign) are no module's
    # evidence, whatever unit their job named (the dossier gives them their own table)
    rows = [r for r in active if not dev.is_foreign(r) and not dev.is_call_path_run(r)]
    notes: list[str] = []
    n_old = len(results.superseded(rows_all))
    if n_old:  # left out as every table leaves them out; said, not silent
        notes.append(f"{n_old} record(s) superseded by a later design revision are left out "
                     "(asp results table --include-superseded lists them)")
    n_prog = sum(1 for r in active if dev.is_call_path_run(r) and not dev.is_foreign(r))
    if n_prog:
        notes.append(f"{n_prog} sequencer program, scenario or system-check run(s) are "
                     "left out: the dossier lists them under their own headings")
    n_foreign = len(active) - len(rows) - n_prog
    if n_foreign:
        notes.append(f"{n_foreign} card run(s) of other designs (harness foreign) are left "
                     "out: the dossier lists them under its own heading")
    info.update(records=len(rows), notes=notes, short=dev.short_ids(rows_all), rows=rows)
    checker = staleness.Checker(root, rows_all) if check_stale else None
    out: dict[str, ModEvidence] = {}
    by_unit: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        # a mutation record belongs to the module its mutants were planted in (asp mutate
        # --module M), not the study's top it names as unit
        mod = dev.mutated_module(r) if dev.is_mutation(r) else ""
        by_unit.setdefault(mod if mod in modules else r["unit"], []).append(r)
    merged: dict[str, list[tuple[dict[str, Any], str]]] = {}
    for unit, recs in by_unit.items():
        if unit in modules:
            merged.setdefault(unit, []).extend((r, "") for r in recs)
        elif unit in aliases and aliases[unit][0] in modules:
            merged.setdefault(aliases[unit][0], []).extend((r, aliases[unit][1]) for r in recs)
    for unit, pairs in sorted(merged.items()):
        recs = [r for r, _ in pairs]
        via_of = {r["id"]: v for r, v in pairs}
        ev = ModEvidence(records=len(recs))
        groups: dict[tuple, list[dict[str, Any]]] = {}
        for r in recs:
            if r["link"] not in ("function", "cost"):
                continue
            label = "mutation" if dev.is_mutation(r) else r["tier"]
            cell = r["unit"] if via_of.get(r["id"]) else ""
            # a mutation run over every module (or one whose module was not recorded)
            # stands apart from the run on this module alone
            scope = ("" if not dev.is_mutation(r) or dev.mutated_module(r) == unit
                     else dev.mutated_label(dev.mutated_module(r)))
            groups.setdefault((r["link"], label, r.get("role", "candidate"),
                               " ".join(x for x in (cell, r.get("variant") or "", scope)
                                        if x),
                               str((r.get("params") or {}).get("SCOPE", ""))), []).append(r)
        for (link, label, role, variant, _scope), grp in sorted(groups.items()):
            here = [r for r in grp if not _at_point(r, point)]
            # the latest; records of one second in the file's order (an id is random)
            order = {r["id"]: n for n, r in enumerate(grp)}
            pick = max(here or grp, key=lambda r: (r["ts"], order[r["id"]]))
            diff = _at_point(pick, point)
            # a proof that passed without being proven (vacuity unchecked): neither ok nor
            # failed, a gap
            gap = ("not proven" if results.query.formal_verdict(pick) == "vacuity_unchecked"
                   else "")
            if link == "function":
                tier, text = _function_text(pick)
                if dev.is_mutation(pick):  # earlier fresh runs' survivors, said on the line
                    text += _earlier_survivors(root, grp, pick, checker)
            else:
                tier, text = label, _cost_text(pick)
                if not text:
                    continue
            item = Item(tier=tier, text=text, rid=info["short"].get(pick["id"], pick["id"]),
                        full_id=pick["id"], ok=results.query.passed(pick) and not gap,
                        gap=gap,
                        elsewhere=", ".join(diff), estimated=bool(pick.get("estimated")),
                        variant=variant, role=role, via=via_of.get(pick["id"], ""))
            if checker is not None:
                f = checker.check(pick)
                if f.stale:
                    item.stale = True
                    item.stale_why = "; ".join(f"{a}: {b}" for a, b in f.real[:2])
            (ev.function if link == "function" else ev.cost).append(item)
        order = {t: k for k, t in enumerate(TIER_ORDER + ("mutation",))}
        ev.function.sort(key=lambda i: (order.get(i.tier, 99), i.role, i.variant))
        ev.cost.sort(key=lambda i: (order.get(i.tier, 99), i.role, i.variant))
        out[unit] = ev
    if checker is not None:
        checker.close()
    return out, info


def sidecar_aliases(root: Path, modules: set[str]) -> dict[str, tuple[str, str]]:
    """Record units that name a cell variant rather than a module: each sidecar
    ``<name>.toml`` (``name = ...``) whose ``<name>.sv`` says it was generated from a
    module's file (``GENERATED ... from hw/rtl/<module>.sv``), or whose ``source`` names
    that file, maps ``name`` to that module. Units that are modules map to nothing."""
    import re

    from agentsparse.harness.cells import sidecars

    out: dict[str, tuple[str, str]] = {}
    for toml, meta in sidecars(root):  # the one sidecar finder
        rel = toml.relative_to(root)
        name = meta["name"]
        if name in modules:
            continue
        sv = toml.with_suffix(".sv")
        target = None
        if sv.is_file():
            head = "\n".join(sv.read_text(errors="replace").splitlines()[:3])
            m = re.search(r"GENERATED.*?\bfrom\s+(\S+?)\.sv\b", head)
            if m and Path(m.group(1)).name in modules:
                target = Path(m.group(1)).name
        if target is None:
            m = re.search(r"hw/rtl/([A-Za-z_]\w*)\.sv", str(meta.get("source", "")))
            if m and m.group(1) in modules:
                target = m.group(1)
        if target:
            params = meta.get("params") or {}
            point = ", ".join(f"{k}={v}" for k, v in params.items())
            out[name] = (target, f"cell variant {name}" + (f" ({point})" if point else "")
                         + f", mapped through {rel}")
    return out
