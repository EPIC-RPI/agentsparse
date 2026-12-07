"""The card's memories and the rate a kernel master gets from them, from a data file
(``data/<name>.toml``; format in the U280 file's header). Each number keeps its source and
kind; a lookup that falls back to a derived or assumed number says so in its note."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATA = Path(__file__).parent / "data"
KINDS = ("measured", "published", "config", "assumed")


class CardError(ValueError):
    pass


@dataclass
class Memory:
    """One kind of memory: ``count`` instances ``<kind>[i]`` of ``capacity`` bytes."""

    kind: str
    count: int
    capacity: int
    slr: list[str]
    masters_per_memory: int
    raw: float | None = None  # bytes/s, the memory's interface peak
    rate: float | None = None  # bytes/s the memory sustains for all its masters together
    rate_kind: str = "assumed"
    bank_period: int = 0  # bytes: concurrent regions a multiple of this apart share a bank
    bank_page: int = 0
    default_efficiency: float | None = None
    max_masters: int = 0  # the platform's limit of masters on one instance
    kernel_ports: int = 0  # the kernel's masters on all instances of this kind together
    topology: list[str] = field(default_factory=list)  # xclbin MEM_TOPOLOGY tags, if not <kind>[i]
    src: dict[str, str] = field(default_factory=dict)

    def name(self, i: int) -> str:
        return f"{self.kind}[{i}]"

    def slr_of(self, i: int) -> str:
        return self.slr[i] if len(self.slr) > 1 else self.slr[0]

    def tag(self, i: int) -> str:
        """Instance ``i``'s name in an xclbin's memory topology (``HBM[3]``, ``bank0``)."""
        return self.topology[i] if self.topology else self.name(i)


@dataclass
class Rate:
    """A master's rate for one access shape, with what it rests on."""

    value: float
    kind: str  # measured | published | config | assumed | derived
    note: str


@dataclass
class Card:
    name: str
    platform: str
    memories: dict[str, Memory]
    masters: list[dict[str, Any]]
    gathers: list[dict[str, Any]]
    path: str

    def memory(self, kind: str) -> Memory:
        if kind not in self.memories:
            raise CardError(f"card {self.name} ({self.path}): no memory {kind!r} (has "
                            f"{list(self.memories)})")
        return self.memories[kind]

    def master_rate(self, kind: str, width: int, clock_mhz: float) -> Rate:
        """Sequential read rate of one ``width``-bit master at ``clock_mhz`` on ``kind``."""
        mem = self.memory(kind)
        peak = width / 8 * clock_mhz * 1e6
        for m in self.masters:
            if (m["memory"], m["width"], m["clock_mhz"]) == (kind, width, clock_mhz):
                return Rate(float(m["rate"]), m["kind"], m["src"])
        same = [m for m in self.masters if (m["memory"], m["width"]) == (kind, width)]
        if same:
            m = min(same, key=lambda m: abs(m["clock_mhz"] - clock_mhz))
            eff = m["rate"] / (width / 8 * m["clock_mhz"] * 1e6)
            note = (f"{kind} {width}-bit at {clock_mhz:g} MHz not listed: the efficiency "
                    f"{eff:.3f} of the {m['clock_mhz']:g} MHz entry ({m['kind']}) applied")
        elif mem.default_efficiency is not None:
            eff = mem.default_efficiency
            note = (f"{kind} {width}-bit at {clock_mhz:g} MHz not listed: "
                    f"{mem.src.get('default_efficiency', 'default efficiency')}")
        else:
            raise CardError(f"card {self.name}: no rate for a {width}-bit master on {kind} "
                            f"and no default_efficiency")
        value = eff * peak
        if mem.rate is not None and value > mem.rate:
            value, note = mem.rate, note + f"; capped at the memory's {mem.rate / 1e9:.2f} GB/s"
        return Rate(value, "assumed", note)

    def gather_fraction(self, kind: str, width: int, beats: int) -> Rate:
        """Scattered ``beats``-beat bursts as a fraction of the sequential rate."""
        for g in self.gathers:
            if (g["memory"], g["width"]) == (kind, width):
                table = sorted((int(k), float(v)) for k, v in g["fractions"].items())
                below = [f for b, f in table if b <= beats] or [table[0][1]]
                return Rate(below[-1], g["kind"], g["src"])
        return Rate(1.0, "assumed", f"no gather measurement for a {width}-bit master on "
                    f"{kind}: scattered {beats}-beat bursts taken at the sequential rate")


def load(name_or_path: str | Path = "u280") -> Card:
    """The card data file ``data/<name>.toml``, or a path to one."""
    p = Path(name_or_path)
    if not p.suffix:
        p = DATA / f"{name_or_path}.toml"
    if not p.is_file():
        known = sorted(f.stem for f in DATA.glob("*.toml"))
        raise CardError(f"no card data {p} (known: {known})")
    try:
        raw = tomllib.loads(p.read_text())
        mems = {m["kind"]: _memory(m) for m in raw.get("memory", [])}
        name = raw["name"]
    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError, ValueError) as exc:
        what = f"no {exc}" if isinstance(exc, KeyError) else str(exc)
        raise CardError(f"card data {p} cannot be read: {what}") from exc
    for e in raw.get("master", []) + raw.get("gather", []):
        if e.get("kind") not in KINDS:
            raise CardError(f"{p}: entry {e} has kind {e.get('kind')!r}, one of {KINDS}")
        if not e.get("src"):
            raise CardError(f"{p}: entry {e} has no src")
    return Card(name=name, platform=raw.get("platform", ""), memories=mems,
                masters=raw.get("master", []), gathers=raw.get("gather", []), path=str(p))


def _memory(m: dict[str, Any]) -> Memory:
    """One ``[[memory]]`` entry; raises ValueError when its ``topology`` names are neither
    absent nor one per instance."""
    mem = Memory(
        kind=m["kind"], count=int(m["count"]), capacity=int(m["capacity"]),
        slr=list(m.get("slr", ["?"])), masters_per_memory=int(m["masters_per_memory"]),
        raw=m.get("raw"), rate=m.get("rate"), rate_kind=m.get("rate_kind", "assumed"),
        bank_period=int(m.get("bank_period", 0)), bank_page=int(m.get("bank_page", 0)),
        default_efficiency=m.get("default_efficiency"),
        max_masters=int(m.get("max_masters", 0)),
        kernel_ports=int(m.get("kernel_ports", 0)), topology=list(m.get("topology", [])),
        src={k[:-4]: v for k, v in m.items() if k.endswith("_src")})
    if mem.topology and len(mem.topology) != mem.count:
        raise ValueError(f"memory {mem.kind}: {len(mem.topology)} topology names for "
                         f"{mem.count} instances (give one per instance, or none)")
    return mem
