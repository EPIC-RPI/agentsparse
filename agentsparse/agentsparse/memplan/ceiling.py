"""Bytes a token on each memory and the bandwidth-bound tokens-a-second ceiling.

A token runs the plan's phases one after another (batch 1: a layer's attention cannot
overlap its projections); the units of a phase run in parallel. A phase takes the longest
of its terms:

- each master: the bytes it reads a token over its rate (the card's sequential rate for
  its memory, width and clock; a gather resident at the measured fraction for its burst);
- each memory: the bytes all its masters read in the phase over the memory's own rate;
- each unit with ``cycles_per_token``: those cycles at its clock (a compute or a measured
  cycle count that already includes the unit's own memory stalls).

The ceiling is one over the sum of the phases; the binding constraint is the longest
phase's longest term. Everything here is an upper bound: no contention between masters on
different memories, no host dispatch, no writes, no prefill.
"""

from __future__ import annotations

from typing import Any

from .card import Card
from .place import Placement
from .spec import Point

MODEL_ASSUMPTIONS = (
    "masters on different memories do not slow each other (never measured with several of "
    "our masters at once)",
    "phases do not overlap (batch 1); units within a phase run in parallel",
    "reads only: writes (a KV append) and host dispatch are not in the ceiling",
)


def ceiling(point: Point, card: Card, pl: Placement) -> dict[str, Any]:
    by_name = {r.name: r for r in point.residents}
    assumptions: list[str] = []
    phases: dict[str, list[dict[str, Any]]] = {}
    mem_bytes: dict[tuple[str, str], float] = {}
    for m in pl.masters:
        unit = point.units[m.unit]
        kind = m.key[2]
        base = card.master_rate(kind, unit.width, unit.clock_mhz)
        if base.kind == "assumed":
            assumptions.append(f"master rate: {base.note}")
        seconds, read, notes = 0.0, 0.0, []
        for reg in m.regions:
            res = by_name[reg.resident]
            rate = base.value
            if res.shape == "gather":
                frac = card.gather_fraction(kind, unit.width, res.beats)
                rate *= frac.value
                notes.append(f"{res.name} gathers {res.beats}-beat bursts at {frac.value:.2f}")
                if frac.kind == "assumed":
                    assumptions.append(f"gather: {frac.note}")
            seconds += reg.read / rate
            read += reg.read
        key = (unit.phase, m.memory.name)
        mem_bytes[key] = mem_bytes.get(key, 0.0) + read
        detail = (f"{_mb(read)} a token at {base.value / 1e9:.2f} GB/s ({base.kind}, "
                  f"{unit.width}-bit, {unit.clock_mhz:g} MHz)")
        phases.setdefault(unit.phase, []).append({
            "term": "master", "what": f"master {m.name} ({m.unit} {m.instance}) on "
            f"{m.memory.name}", "seconds": seconds, "bytes": read,
            "detail": "; ".join([detail, *notes])})
    for (phase, mname), read in mem_bytes.items():
        spec = pl.memory(mname).spec
        if spec.rate is None or read == 0:
            continue
        if spec.rate_kind == "assumed":
            assumptions.append(f"{spec.kind} rate {spec.rate / 1e9:.2f} GB/s: "
                               f"{spec.src.get('rate', '')}")
        phases[phase].append({"term": "memory", "what": f"memory {mname}",
                              "seconds": read / spec.rate, "bytes": read,
                              "detail": f"{_mb(read)} a token at {spec.rate / 1e9:.2f} GB/s "
                              f"({spec.rate_kind})"})
    for u in point.units.values():
        if u.cycles_per_token > 0:
            phases.setdefault(u.phase, []).append({
                "term": "compute", "what": f"unit {u.name} ({u.count} instance(s))",
                "seconds": u.cycles_per_token / (u.clock_mhz * 1e6), "bytes": 0.0,
                "detail": f"{u.cycles_per_token:,.0f} cycles a token per instance at "
                          f"{u.clock_mhz:g} MHz (the plan's cycles_per_token)"})
    order = list(dict.fromkeys(u.phase for u in point.units.values()))
    out_phases = []
    for name in order:
        terms = phases.get(name, [])
        if not terms:
            continue
        top = max(terms, key=lambda t: t["seconds"])
        out_phases.append({"phase": name, "seconds": top["seconds"], "binding": top,
                           "terms": sorted(terms, key=lambda t: -t["seconds"])})
    total = sum(p["seconds"] for p in out_phases)
    worst = max(out_phases, key=lambda p: p["seconds"]) if out_phases else None
    for name, (kind, text) in point.sources.items():
        if kind == "assumed":
            assumptions.append(f"{name}: {text}")
    reads: dict[str, float] = {}
    for reg in pl.regions:
        reads[reg.memory] = reads.get(reg.memory, 0.0) + reg.read
    by_kind: dict[str, float] = {}
    for name, b in reads.items():
        kind = name.split("[")[0]
        by_kind[kind] = by_kind.get(kind, 0.0) + b
    return {
        "phases": out_phases, "token_seconds": total,
        "tok_s": (1.0 / total) if total > 0 else None,
        "binding": (f"phase {worst['phase']}: {worst['binding']['what']}, "
                    f"{worst['binding']['detail']}") if worst else None,
        "read_per_token": reads, "read_per_token_by_kind": by_kind,
        "assumptions": list(dict.fromkeys([*assumptions, *MODEL_ASSUMPTIONS])),
    }


def _mb(b: float) -> str:
    return f"{b / 1e6:,.2f} MB"
