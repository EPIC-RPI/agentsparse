"""The plan file (TOML; format in ``docs/memplan.md``): parameters, an optional sweep,
the kernel's units and the residents they read. :func:`load` checks the file's shape;
:func:`points` evaluates it at every sweep point into plain numbers."""

from __future__ import annotations

import itertools
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .expr import ExprError, evaluate

SHAPES = ("stream", "gather")
SOURCE_KINDS = ("measured", "simulated", "published", "config", "derived", "assumed")
UNIT_KEYS = {"name", "count", "phase", "width", "clock_mhz", "cycles_per_token", "args",
             "engines"}
RES_KEYS = {"name", "bytes", "unit", "shards", "memory", "read", "per", "frames", "shape",
            "beats", "share", "beside", "assume"}
TOP_KEYS = {"card", "clock_mhz", "kernel", "sweep", "params", "source", "unit", "resident",
            "reserve", "title"}
MEM_RE = re.compile(r"^([A-Z]+)(?:\[(\d+)(?::(\d+))?\])?$")


class PlanError(ValueError):
    pass


@dataclass
class Unit:
    name: str
    count: int
    phase: str
    width: int
    clock_mhz: float
    cycles_per_token: float
    args: dict[str, str]  # memory kind (or "*") -> kernel argument pattern
    engines: str | None


@dataclass
class Resident:
    name: str
    bytes: int
    unit: str
    shards: int
    memory: list[tuple[str, list[int] | None]]  # (kind, allowed indices or None) in order
    read_per_token: float
    shape: str
    beats: int
    share: str | None
    beside: str | None = None  # a resident whose memory this one's own master shares
    assume: str = ""  # the stated latency assumption of that sharing


@dataclass
class Point:
    """The plan evaluated at one sweep point."""

    values: dict[str, Any]  # the sweep axes' values at this point
    env: dict[str, Any]
    clock_mhz: float
    units: dict[str, Unit]
    residents: list[Resident]
    reserve: list[str]
    sources: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass
class Plan:
    path: str
    raw: dict[str, Any]
    title: str
    card: str
    kernel: str
    shell: str


def load(path: str | Path) -> Plan:
    p = Path(path)
    try:
        raw = tomllib.loads(p.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PlanError(f"{p}: {exc}") from None
    bad = sorted(set(raw) - TOP_KEYS)
    if bad:
        raise PlanError(f"{p}: unknown keys {bad} (known: {sorted(TOP_KEYS)})")
    for u in raw.get("unit", []):
        _keys(u, UNIT_KEYS, f"unit {u.get('name')!r}", ("name", "count", "phase"))
    for r in raw.get("resident", []):
        _keys(r, RES_KEYS, f"resident {r.get('name')!r}", ("name", "bytes", "unit", "memory",
                                                           "read"))
    if not raw.get("unit") or not raw.get("resident"):
        raise PlanError(f"{p}: a plan needs at least one [[unit]] and one [[resident]]")
    kernel = raw.get("kernel", {})
    shell = kernel.get("shell", "generic")
    if shell not in ("generic", "operator"):
        raise PlanError(f"{p}: kernel.shell {shell!r}: generic or operator")
    return Plan(path=str(p), raw=raw, title=raw.get("title", p.stem), card=raw.get("card", "u280"),
                kernel=kernel.get("name", "krnl"), shell=shell)


def _keys(d: dict[str, Any], known: set[str], what: str, required: tuple[str, ...]) -> None:
    bad = sorted(set(d) - known)
    if bad:
        raise PlanError(f"{what}: unknown keys {bad} (known: {sorted(known)})")
    missing = [k for k in required if k not in d]
    if missing:
        raise PlanError(f"{what}: missing {missing}")


def axes(plan: Plan, fixed: dict[str, Any]) -> list[dict[str, Any]]:
    """Every sweep point (the axes' product in file order); ``fixed`` pins axes or
    parameters (``--set``)."""
    sweep = dict(plan.raw.get("sweep", {}))
    for k, v in sweep.items():
        if not isinstance(v, list) or not v:
            raise PlanError(f"sweep.{k}: a non-empty list")
    known = set(sweep) | set(plan.raw.get("params", {}))
    for k in fixed:
        if k not in known:
            raise PlanError(f"--set {k}: neither a sweep axis nor a parameter "
                            f"(known: {sorted(known)})")
        sweep.pop(k, None)
    names = list(sweep)
    return [dict(zip(names, combo, strict=True)) | dict(fixed)
            for combo in itertools.product(*(sweep[n] for n in names))]


def points(plan: Plan, fixed: dict[str, Any] | None = None) -> list[Point]:
    return [evaluate_point(plan, values) for values in axes(plan, dict(fixed or {}))]


def evaluate_point(plan: Plan, values: dict[str, Any]) -> Point:
    raw = plan.raw
    env: dict[str, Any] = dict(values)
    for k, v in raw.get("params", {}).items():
        if k not in values:
            env[k] = evaluate(v, env, f"params.{k}")
    clock = _positive(evaluate(raw.get("clock_mhz", 300), env, "clock_mhz"), "clock_mhz")
    units: dict[str, Unit] = {}
    for u in raw["unit"]:
        name = u["name"]
        what = f"unit {name}"
        args = u.get("args", f"{name}{{k}}_{{mem}}")
        args = {"*": args} if isinstance(args, str) else dict(args)
        units[name] = Unit(
            name=name, count=_int(u["count"], env, f"{what}.count", lo=1),
            phase=str(u["phase"]), width=_int(u.get("width", 256), env, f"{what}.width", lo=8),
            clock_mhz=_positive(evaluate(u.get("clock_mhz", clock), env, f"{what}.clock_mhz"),
                                f"{what}.clock_mhz"),
            cycles_per_token=_at_least_0(evaluate(u.get("cycles_per_token", 0), env,
                                                  f"{what}.cycles_per_token"),
                                         f"{what}.cycles_per_token"),
            args=args, engines=u.get("engines"))
        if units[name].width & (units[name].width - 1):
            raise PlanError(f"{what}: width {units[name].width}, a power of two (bits)")
    residents = []
    for r in raw["resident"]:
        residents.append(_resident(r, env, units))
    names = [r.name for r in residents]
    if len(set(names)) != len(names):
        raise PlanError(f"two residents share a name: {names}")
    sources = {}
    for k, v in raw.get("source", {}).items():
        kind, _, text = str(v).partition(":")
        if kind.strip() not in SOURCE_KINDS:
            raise PlanError(f"source.{k}: {v!r} starts with one of {SOURCE_KINDS} and ':'")
        sources[k] = (kind.strip(), text.strip())
    return Point(values=values, env=env, clock_mhz=clock, units=units, residents=residents,
                 reserve=list(raw.get("reserve", [])), sources=sources)


def _resident(r: dict[str, Any], env: dict[str, Any], units: dict[str, Unit]) -> Resident:
    what = f"resident {r['name']}"
    if r["unit"] not in units:
        raise PlanError(f"{what}: unit {r['unit']!r} is not declared (units: {list(units)})")
    unit = units[r["unit"]]
    shards = _int(r.get("shards", unit.count), env, f"{what}.shards", lo=1)
    if shards % unit.count:
        raise PlanError(f"{what}: {shards} shards over {unit.count} instances of "
                        f"{unit.name}: a multiple of the instance count")
    per = r.get("per", "token")
    read = _at_least_0(evaluate(r["read"], env, f"{what}.read"), f"{what}.read",
                       "bytes read a token")
    if per == "frame":
        if "frames" not in r:
            raise PlanError(f"{what}: per = 'frame' needs frames (frames a token)")
        read *= _at_least_0(evaluate(r["frames"], env, f"{what}.frames"), f"{what}.frames",
                            "frames a token")
    elif per != "token":
        raise PlanError(f"{what}: per {per!r}: token or frame")
    shape = r.get("shape", "stream")
    if shape not in SHAPES:  # an expression choosing one
        shape = evaluate(shape, env, f"{what}.shape")
    if shape not in SHAPES:
        raise PlanError(f"{what}: shape {shape!r}, one of {SHAPES}")
    prefs = r["memory"] if isinstance(r["memory"], list) else [r["memory"]]
    return Resident(name=r["name"], bytes=_int(r["bytes"], env, f"{what}.bytes", lo=0),
                    unit=unit.name, shards=shards, memory=[parse_memory(m, what) for m in prefs],
                    read_per_token=read, shape=shape,
                    beats=_int(r.get("beats", 16), env, f"{what}.beats", lo=1),
                    share=r.get("share"), **_beside(r, what))


def _beside(r: dict[str, Any], what: str) -> dict[str, Any]:
    """``beside = "<resident>"`` with its ``assume``: this resident's own master on the
    memory of that resident's master, past the card's masters a memory (2026-11-27: six
    small tables beside weight streams, one pseudo-channel each, had to be bound by hand).
    The latency assumption is required: the masters of one pseudo-channel take turns."""
    if "beside" not in r:
        if "assume" in r:
            raise PlanError(f"{what}: assume without beside")
        return {}
    if not str(r.get("assume", "")).strip():
        raise PlanError(f"{what}: beside = {r['beside']!r} needs assume = \"...\": the "
                        "latency this resident's reads may take while the other master "
                        "streams on the same memory (they take turns at its controller)")
    if r["beside"] == r["name"]:
        raise PlanError(f"{what}: beside names itself")
    return {"beside": str(r["beside"]), "assume": str(r["assume"]).strip()}


def parse_memory(text: str, what: str = "memory") -> tuple[str, list[int] | None]:
    """``HBM`` (any), ``HBM[3]``, ``HBM[24:31]`` (inclusive, as in ``sp=``)."""
    m = MEM_RE.match(str(text).strip())
    if not m:
        raise PlanError(f"{what}: memory {text!r}: KIND, KIND[i] or KIND[a:b]")
    kind, a, b = m.group(1), m.group(2), m.group(3)
    if a is None:
        return kind, None
    lo, hi = int(a), int(b if b is not None else a)
    if hi < lo:
        raise PlanError(f"{what}: memory {text!r}: empty range")
    return kind, list(range(lo, hi + 1))


def _number(x: Any, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
        raise PlanError(f"{what}: {x!r}, a finite number")
    return float(x)


def _positive(x: Any, what: str) -> float:
    """A clock: above 0 (a rate divides by it)."""
    v = _number(x, what)
    if v <= 0:
        raise PlanError(f"{what}: {x!r}, a clock above 0 MHz")
    return v


def _at_least_0(x: Any, what: str, meaning: str = "a count") -> float:
    """Bytes, frames or cycles a token: 0 or more (a negative one would cancel another
    resident's reads and raise the ceiling)."""
    v = _number(x, what)
    if v < 0:
        raise PlanError(f"{what}: {x!r}; {meaning} cannot be negative")
    return v


def check_indices(text: str, kind: str, idx: list[int] | None, count: int, what: str) -> None:
    """``KIND[i]`` / ``KIND[a:b]`` against the card's ``count`` memories of ``kind``."""
    bad = [i for i in idx or () if i >= count]
    if bad:
        raise PlanError(f"{what}: {text!r}: the card has {kind}[0:{count - 1}] "
                        f"({count} memories), not {kind}[{bad[0]}]")


def _int(v: Any, env: dict[str, Any], what: str, lo: int) -> int:
    try:
        x = evaluate(v, env, what)
    except ExprError as exc:
        raise PlanError(str(exc)) from None
    if isinstance(x, float):
        if not math.isfinite(x):
            raise PlanError(f"{what}: {x}")
        if what.endswith(".bytes"):
            x = math.ceil(x)
        elif x.is_integer():
            x = int(x)
    if not isinstance(x, int) or x < lo:
        raise PlanError(f"{what}: {x!r}, an integer of at least {lo}")
    return x
