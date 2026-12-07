"""Greedy placement of a plan point's residents on the card's memories.

Rules (``docs/memplan.md``):

- A unit instance reads a memory through a master bound to that one memory: every shard
  it holds there sits inside it, so no master crosses the HBM lateral switch, and a shard
  larger than one memory is refused rather than spilled into a neighbour.
- Masters are keyed by (unit, instance, memory kind, group); the group is the resident's
  ``share`` tag, else its name. Two residents share a master only if they declare the same
  ``share`` tag; otherwise each gets its own master, and on HBM its own pseudo-channel
  (``masters_per_memory`` of the card, 1 for HBM). A shared master goes on a memory inside
  the range every resident of its group declares for that kind (``HBM[24:31]``); ranges
  that do not meet are refused.
- A resident that declares ``beside = "<resident>"`` (and the latency it assumes,
  ``assume``) gets its own master on the memory of that resident's master for the same
  instance (else its first), past the card's ``masters_per_memory``: declared sharing of a
  pseudo-channel, for a small table beside a large stream. The named resident must come
  before it in the file.
- Residents are placed in file order, instance by instance; a resident tries the kinds of
  its ``memory`` list in order. A new master takes the memory with the fewest masters (then
  the lowest index) that has room.
- On a memory with banks (HBM: 16 banks of 1 KiB, period 16 KiB), each region starts on its
  own bank window: base = residue modulo the period, residues 1 KiB apart for 16-beat or
  sequential reads, 4 KiB for 4-beat gathers (the measured trap and its fix). A window is
  taken modulo the period: one that runs past the period's end also covers its first
  banks. Elsewhere a region starts on a 4 KiB boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .card import Card, Memory
from .spec import PlanError, Point, Resident, check_indices, parse_memory

ALIGN = 4096


@dataclass
class Region:
    resident: str
    shard: int
    memory: str
    base: int
    bytes: int
    read: float  # bytes a token
    master: str = ""


@dataclass
class MemState:
    spec: Memory
    index: int
    reserved: bool = False
    cursor: int = 0
    regions: list[Region] = field(default_factory=list)
    masters: list[str] = field(default_factory=list)  # master keys as text, then names
    windows: list[tuple[int, int]] = field(default_factory=list)  # (residue, span)

    @property
    def name(self) -> str:
        return self.spec.name(self.index)

    @property
    def free(self) -> int:
        return self.spec.capacity - self.cursor


@dataclass
class Master:
    key: tuple[str, int, str, str]  # unit, instance, kind, group
    memory: MemState
    regions: list[Region] = field(default_factory=list)
    name: str = ""
    assumed: list[str] = field(default_factory=list)  # declared sharing of its memory

    @property
    def unit(self) -> str:
        return self.key[0]

    @property
    def instance(self) -> int:
        return self.key[1]


@dataclass
class Placement:
    mems: dict[str, list[MemState]]
    masters: list[Master]
    regions: list[Region]
    refusals: list[str]
    warnings: list[str]

    @property
    def ok(self) -> bool:
        return not self.refusals

    def memory(self, name: str) -> MemState:
        kind, idx = parse_memory(name)
        return self.mems[kind][idx[0]]


def bank_step(mem: Memory, res: Resident) -> int:
    """The bank window one region of ``res`` needs: one bank page for sequential reads and
    bursts of 16 beats or more, a page per 16/beats otherwise (4 KiB at 4 beats)."""
    if not mem.bank_period:
        return 0
    pages = 1 if res.shape == "stream" or res.beats >= 16 else -(-16 // res.beats)
    return min(mem.bank_page * pages, mem.bank_period)


def _clash(r: int, step: int, w: int, span: int, period: int) -> bool:
    """Whether bank windows ``[r, r + step)`` and ``[w, w + span)`` meet modulo ``period``
    (a window past the period's end wraps onto its first banks)."""
    return any(r < w + k + span and w + k < r + step for k in (-period, 0, period))


def _fit(ms: MemState, sizes: list[int], step: int
         ) -> tuple[list[tuple[int, int]], int, list[tuple[int, int]], int] | None:
    """Bases for ``sizes`` back to back in ``ms`` (each on a free bank window when the
    memory has banks), without changing ``ms``: (bases with residues, new cursor, new
    windows, windows that had to be shared) or None when they do not fit."""
    period = ms.spec.bank_period
    cursor, windows, shared, out = ms.cursor, list(ms.windows), 0, []
    for size in sizes:
        if period:
            cands = range(0, period, step)
            clash = {r: sum(1 for (w, s) in windows if _clash(r, step, w, s, period))
                     for r in cands}
            r = min(cands, key=lambda r: (clash[r], r))
            shared += clash[r] > 0
            base = cursor + (r - cursor) % period
            windows.append((r, step))
        else:
            r, base = -1, -(-cursor // ALIGN) * ALIGN
        if base + size > ms.spec.capacity:
            return None
        out.append((base, r))
        cursor = base + size
    return out, cursor, windows, shared


def place(point: Point, card: Card, reserve: list[str] = ()) -> Placement:
    mems = {k: [MemState(m, i) for i in range(m.count)] for k, m in card.memories.items()}
    for text in [*point.reserve, *reserve]:
        kind, idx = parse_memory(text, "reserve")
        if kind not in mems:
            raise PlanError(f"reserve {text!r}: the card has no {kind}")
        check_indices(text, kind, idx, len(mems[kind]), "reserve")
        for i in idx if idx is not None else range(len(mems[kind])):
            mems[kind][i].reserved = True
    masters: dict[tuple[str, int, str, str], Master] = {}
    regions: list[Region] = []
    refusals: list[str] = []
    warnings: list[str] = []
    ranges = _group_ranges(point, mems)
    for res in point.residents:
        unit = point.units[res.unit]
        per = res.shards // unit.count
        shard_bytes = -(-res.bytes // res.shards)
        for inst in range(unit.count):
            ids = list(range(inst * per, (inst + 1) * per))
            why = []
            for kind, allowed in res.memory:
                got = _place_one(res, inst, ids, shard_bytes, kind,
                                 ranges.get((res.unit, kind, res.share or res.name), allowed),
                                 mems, masters, card, why)
                if got is not None:
                    regions.extend(got[0])
                    if got[1]:
                        warnings.append(f"{got[2]}: {got[1]} region(s) of {res.name} share a "
                                        "bank window with another region (more concurrent "
                                        "regions than banks): expect the 1-14 % trap loss "
                                        "unless each stream takes 2+ consecutive 16-beat "
                                        "requests a turn")
                    break
            else:
                refusals.append(f"{res.name} shard(s) {ids[0]}..{ids[-1]} of {unit.name} "
                                f"instance {inst} ({_mb(shard_bytes * per)}): "
                                + "; ".join(why))
    out = list(masters.values())
    _name_masters(out, point)
    for kind, spec in card.memories.items():  # the platform's ports for the kernel's masters
        n = sum(1 for m in out if m.key[2] == kind)
        if spec.kernel_ports and n > spec.kernel_ports:
            refusals.append(f"{kind}: {n} kernel masters, the platform takes {spec.kernel_ports} "
                            f"({spec.src.get('kernel_ports', 'card file')}); v++ refuses such "
                            "a link only after minutes: share masters (share = ...) or move "
                            "residents to another memory")
    for m in out:
        for a in m.assumed:
            n = len(m.memory.masters)
            warnings.append(f"{m.memory.name}: {n} masters by declaration, {m.name} {a} (the "
                            "masters of one memory take turns at its controller: the "
                            "stated latency is an assumption, not a measurement)")
    return Placement(mems=mems, masters=out, regions=regions, refusals=refusals,
                     warnings=warnings)


def _group_ranges(point: Point, mems: dict[str, list[MemState]]
                  ) -> dict[tuple[str, str, str], list[int] | None]:
    """(unit, kind, group) -> the memories of ``kind`` every resident of the group allows
    (None: any); a resident's indices are checked against the card first."""
    out: dict[tuple[str, str, str], list[int] | None] = {}
    for res in point.residents:
        for kind, allowed in res.memory:
            if kind not in mems:
                raise PlanError(f"resident {res.name}: the card has no memory {kind!r}")
            text = kind if not allowed else f"{kind}[{allowed[0]}]" if len(allowed) == 1 \
                else f"{kind}[{allowed[0]}:{allowed[-1]}]"
            check_indices(text, kind, allowed, len(mems[kind]), f"resident {res.name}")
            key = (res.unit, kind, res.share or res.name)
            if allowed is None:
                out.setdefault(key, None)
            else:
                prev = out.get(key)
                out[key] = list(allowed) if prev is None else [i for i in prev if i in allowed]
    return out


def _place_one(res: Resident, inst: int, ids: list[int], shard_bytes: int, kind: str,
               allowed: list[int] | None, mems: dict[str, list[MemState]],
               masters: dict[tuple[str, int, str, str], Master], card: Card, why: list[str]
               ) -> tuple[list[Region], int, str] | None:
    if kind not in mems:
        raise PlanError(f"resident {res.name}: the card has no memory {kind!r}")
    spec = card.memory(kind)
    key = (res.unit, inst, kind, res.share or res.name)
    sizes = [shard_bytes] * len(ids)
    if allowed is not None and not allowed:
        why.append(f"{kind}: the residents sharing master group {key[3]!r} declare {kind} "
                   "ranges that do not meet (one master is bound to one memory)")
        return None
    if key not in masters and res.beside:  # declared sharing of the other's memory
        hosts = [m for m in masters.values() if m.key[2] == kind
                 and any(r.resident == res.beside for r in m.regions)]
        if not hosts:
            why.append(f"{kind}: beside {res.beside!r}, which has no {kind} master placed "
                       "before it (name a resident placed earlier in the file)")
            return None
        host = next((m for m in hosts if m.instance == inst), hosts[0])
        if allowed is not None and host.memory.index not in allowed:
            why.append(f"{kind}: beside {res.beside!r} on {host.memory.name}, outside the "
                       f"range {res.name} declares")
            return None
        cands = [host.memory]
    elif key in masters:
        cands = [masters[key].memory]
        if allowed is not None and cands[0].index not in allowed:  # never placed outside
            why.append(f"{kind}: this instance's master is on {cands[0].name}, outside the "
                       f"range {res.name} declares")
            return None
    else:
        if shard_bytes > spec.capacity:
            why.append(f"{kind}: a shard of {_mb(shard_bytes)} is larger than one {kind} "
                       f"memory ({_mb(spec.capacity)})")
            return None
        pool = [m for m in mems[kind] if allowed is None or m.index in allowed]
        open_ = [m for m in pool if not m.reserved and len(m.masters) < spec.masters_per_memory]
        if not open_:
            why.append(f"{kind}: no memory left for a new master ({len(pool)} considered, "
                       f"{sum(m.reserved for m in pool)} reserved, the rest at "
                       f"{spec.masters_per_memory} master(s) each)")
            return None
        cands = sorted(open_, key=lambda m: (len(m.masters), m.index))
    step = bank_step(spec, res)
    for ms in cands:
        fit = _fit(ms, sizes, step)
        if fit is None:
            continue
        bases, ms.cursor, ms.windows, shared = fit
        if key not in masters:
            masters[key] = Master(key=key, memory=ms)
            ms.masters.append("|".join(map(str, key)))
        read = res.read_per_token / res.shards
        regs = [Region(res.name, sid, ms.name, base, shard_bytes, read)
                for sid, (base, _) in zip(ids, bases, strict=True)]
        ms.regions.extend(regs)
        masters[key].regions.extend(regs)
        if res.beside:
            masters[key].assumed.append(f"beside {res.beside} ({res.name}): {res.assume}")
        return regs, shared, ms.name
    if key in masters:
        ms = cands[0]
        why.append(f"{kind}: this instance's master is on {ms.name}, {_mb(ms.free)} free, "
                   f"needs {_mb(shard_bytes * len(ids))}")
    else:
        best = max(cands, key=lambda m: m.free)
        why.append(f"{kind}: no {kind} memory with a free master has room "
                   f"({len(cands)} with a free master, the largest free {_mb(best.free)}, "
                   f"needs {_mb(shard_bytes * len(ids))})")
    return None


def _name_masters(masters: list[Master], point: Point) -> None:
    groups: dict[tuple[str, str], set[str]] = {}
    for m in masters:
        groups.setdefault((m.unit, m.key[2]), set()).add(m.key[3])
    seen: dict[str, Master] = {}
    for m in masters:
        unit, inst, kind, group = m.key
        args = point.units[unit].args
        pattern = args.get(kind) or args.get("*") or "{unit}{k}_{mem}"
        if len(groups[(unit, kind)]) > 1 and "{group}" not in pattern:
            pattern += "_{group}"
        m.name = pattern.format(k=inst, unit=unit, mem=kind.lower(), group=group)
        if m.name in seen:
            raise PlanError(f"two masters are named {m.name!r} ({seen[m.name].key} and "
                            f"{m.key}): give unit {unit} an args pattern with {{k}}")
        seen[m.name] = m
        for r in m.regions:
            r.master = m.name
        idx = m.memory.masters.index("|".join(map(str, m.key)))
        m.memory.masters[idx] = m.name


def _mb(b: float) -> str:
    return f"{b / 1e6:,.1f} MB"


def summary(pl: Placement) -> dict[str, Any]:
    """Capacity per memory kind and per used memory."""
    kinds = {}
    for kind, ms in pl.mems.items():
        used = sum(m.cursor for m in ms)
        kinds[kind] = {"used": used, "capacity": sum(m.spec.capacity for m in ms),
                       "memories_used": sum(1 for m in ms if m.regions)}
    used = [{"memory": m.name, "slr": m.spec.slr_of(m.index), "used": m.cursor,
             "capacity": m.spec.capacity, "masters": list(m.masters),
             "shared_by_declaration": sorted(a for mm in pl.masters if mm.memory is m
                                             for a in mm.assumed),
             "residents": sorted({r.resident for r in m.regions})}
            for ms in pl.mems.values() for m in ms if m.regions]
    return {"kinds": kinds, "memories": used}
