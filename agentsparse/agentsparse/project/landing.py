"""Landing spots: data descriptions of places a unit could sit, and pricing a measured job there.

A **spot** is a TOML file under ``agentsparse/project/spots/`` (data, not code). It says what
the place is, its clock, request granularity, request cost, concurrency, consumer rate,
per-operation and per-job overheads, its ordering and backpressure rules, and, for every
coefficient, a value or a ``(low, high)`` range with its unit, a status (``documented``,
``measured``, ``inferred``, ``unknown``) and the citation it comes from (a landing-spot
profile file and section, and the primary source named there). A coefficient with status
``unknown`` is usable only with a range, and the file says where the range comes from.
Every spot except the measured reference (``u280_hbm_port``) is ``provisional``.

``asp project request_pricing --spot NAME`` re-prices the measured request mix of each design
point (requests, beats per request, the unit's own fixed cycles) under the spot's
coefficients (:func:`price_job`). Ranges propagate: every ranged coefficient is taken at its
low, nominal and high value (a full grid, both sides of a candidate/baseline pair at the same
grid point, since they share the hardware), and the result is a band. A speedup band that
contains 1 is **inconclusive**, whatever its nominal value. The coefficients whose ranges
move the result most (one at a time, the others nominal) are named in the record's note:
they are what to measure next.

The pricing form, per side of a pair, in cycles of the spot's clock:

    port      = bus_bytes / bandwidth                  (delivered-rate bound, granule-rounded)
    occupancy = spot_requests x latency / in_flight    (Little's law)
    issue     = spot_requests x request_issue          (request generation, serial)
    op_issue  = operations x op_issue                  (copies or descriptors, serial)
    op_occ    = operations x (op_latency + latency) / ops_in_flight
    consumer  = out_bytes / consumer_bandwidth         (output delivery bound)
    cycles    = max(the terms present) x (1 + residual) + sum(job_*) + unit fixed cycles

A spot leaves out the terms it does not have. With the reference spot's coefficients
(the ``axi3_hbm_pc_256`` profile) the form is exactly :func:`hbm_pricing.price_port`, so
``--spot u280_hbm_port`` reproduces ``request_pricing`` to the last bit (tested).

Hooks for the dossier (which this module does not edit): :func:`for_record` (the spot a
projection record was priced at), :func:`band` (a record's low/nominal/high and verdict for a
metric), :func:`checklist_markdown` (the harness differences a dossier must print next to a
projection at that spot).
"""

from __future__ import annotations

import itertools
import json
import math
import re
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SPOT_DIR = Path(__file__).parent / "spots"

STATUSES = ("documented", "measured", "inferred", "unknown")
SPOT_STATUSES = ("reference", "provisional")
# What ``request_bytes`` means at a spot (a stated property of the place, never inferred
# from its status): ``atom`` = every request moves exactly that many bytes, so a shorter
# read is rounded up on the port (a DRAM transaction, a 64 B line); ``max`` = a request moves
# at most that many bytes and a shorter one moves its own (an AXI burst of 1..16 beats, a
# TMA request of up to one 128 B line answered in 32 B sectors).
REQUEST_BYTES_KINDS = ("atom", "max")

# coefficient name -> allowed units. ``job_*`` names are free (summed per job).
UNITS: dict[str, tuple[str, ...]] = {
    "clock_mhz": ("MHz",),
    "request_bytes": ("bytes",),
    "bandwidth": ("GB/s", "B/cycle"),
    "residual": ("fraction",),
    "latency": ("ns", "cycles"),
    "in_flight": ("count",),
    "request_issue": ("ns", "cycles"),
    "consumer_bandwidth": ("GB/s", "B/cycle"),
    "op_max_bytes": ("bytes",),
    "op_issue": ("ns", "cycles"),
    "op_latency": ("ns", "cycles"),
    "ops_in_flight": ("count",),
}
JOB_UNITS = ("ns", "us", "cycles")
REQUIRED = ("clock_mhz", "request_bytes", "bandwidth")
OP_TERMS = ("op_issue", "op_latency", "ops_in_flight")

Coeffs = dict[str, float]


class SpotError(ValueError):
    """A spot file is malformed, or a spot reference cannot be resolved."""


@dataclass(frozen=True)
class Coefficient:
    name: str
    value: float
    unit: str
    status: str
    source: str
    low: float | None = None
    high: float | None = None
    range: str = ""  # where the range comes from
    doc: str = ""
    measure: str = ""  # how to measure it (what would narrow the band)
    stated: bool = False  # pinned on the command line (NAME[coef=value])

    @property
    def ranged(self) -> bool:
        return self.low is not None and self.high is not None and self.low != self.high

    @property
    def points(self) -> tuple[float, ...]:
        """low, nominal, high (deduplicated, in that order)."""
        if not self.ranged:
            return (self.value,)
        out: list[float] = []
        for v in (self.low, self.value, self.high):
            if v not in out:
                out.append(float(v))  # type: ignore[arg-type]
        return tuple(out)

    def text(self) -> str:
        rng = f" [{_g(self.low)} .. {_g(self.high)}]" if self.ranged else ""
        return f"{_g(self.value)}{rng} {self.unit}"


@dataclass(frozen=True)
class Difference:
    topic: str
    harness: str
    spot: str
    consequence: str
    source: str


@dataclass(frozen=True)
class Spot:
    name: str
    title: str
    status: str
    what: str
    placement: str
    scope: str
    harness: str
    profile: str
    ordering: str
    backpressure: str
    coefficients: dict[str, Coefficient]
    differences: tuple[Difference, ...]
    request_bytes_kind: str = "atom"
    not_modelled: tuple[str, ...] = ()
    path: Path | None = None
    overrides: dict[str, float] = field(default_factory=dict)

    @property
    def provisional(self) -> bool:
        return self.status != "reference"

    @property
    def ref(self) -> str:
        """The spot reference as written on the command line (with any overrides)."""
        if not self.overrides:
            return self.name
        inner = ",".join(f"{k}={_g(v)}" for k, v in sorted(self.overrides.items()))
        return f"{self.name}[{inner}]"

    def nominal(self) -> Coeffs:
        return {k: c.value for k, c in self.coefficients.items()}

    def ranged(self) -> list[Coefficient]:
        return [c for c in self.coefficients.values() if c.ranged]

    def unit_of(self, name: str) -> str:
        return self.coefficients[name].unit

    def with_overrides(self, overrides: dict[str, float]) -> Spot:
        """The spot with some coefficients pinned to a stated value (no range)."""
        coeffs = dict(self.coefficients)
        for k, v in overrides.items():
            if k not in coeffs:
                raise SpotError(f"spot {self.name} has no coefficient {k!r}; it has "
                                f"{sorted(coeffs)}")
            c = coeffs[k]
            coeffs[k] = Coefficient(k, float(v), c.unit, c.status, "stated on the command line",
                                    doc=c.doc, measure=c.measure, stated=True)
        return Spot(**{**self.__dict__, "coefficients": coeffs,
                       "overrides": {**self.overrides, **overrides}})

    def checklist(self) -> list[Difference]:
        return list(self.differences)


def _g(v: float | None) -> str:
    if v is None:
        return "-"
    if float(v).is_integer() and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.4g}"


# --- loading ---------------------------------------------------------------------------


def _coefficient(name: str, d: dict[str, Any], where: str) -> Coefficient:
    errs: list[str] = []
    for key in ("value", "unit", "status", "source"):
        if key not in d:
            errs.append(f"{where}.{name}: missing {key!r}")
    if errs:
        raise SpotError("; ".join(errs))
    unit, status = str(d["unit"]), str(d["status"])
    allowed = JOB_UNITS if name.startswith("job_") else UNITS.get(name)
    if allowed is None:
        raise SpotError(f"{where}.{name}: unknown coefficient (known: {sorted(UNITS)} and "
                        "job_*)")
    if unit not in allowed:
        raise SpotError(f"{where}.{name}: unit {unit!r} not in {allowed}")
    if status not in STATUSES:
        raise SpotError(f"{where}.{name}: status {status!r} not in {STATUSES}")
    if "§" not in str(d["source"]):
        raise SpotError(f"{where}.{name}: the source must cite a profile section (§)")
    low, high = d.get("low"), d.get("high")
    if (low is None) != (high is None):
        raise SpotError(f"{where}.{name}: give both low and high, or neither")
    value = float(d["value"])
    if low is not None:
        low, high = float(low), float(high)
        if not low <= value <= high:
            raise SpotError(f"{where}.{name}: need low <= value <= high, got {low}, {value}, "
                            f"{high}")
        if low != high and not str(d.get("range", "")).strip():
            raise SpotError(f"{where}.{name}: a range needs `range` (where it comes from)")
    if status == "unknown" and (low is None or low == high):
        raise SpotError(f"{where}.{name}: an unknown coefficient is usable only with a range")
    if value < 0 or (low is not None and low < 0):
        raise SpotError(f"{where}.{name}: coefficients are not negative")
    if name in ("bandwidth", "consumer_bandwidth", "in_flight", "ops_in_flight",
                "request_bytes", "op_max_bytes", "clock_mhz") and (low or value) <= 0:
        raise SpotError(f"{where}.{name}: must be positive")
    return Coefficient(name, value, unit, status, str(d["source"]), low, high,
                       str(d.get("range", "")), str(d.get("doc", "")),
                       str(d.get("measure", "")))


def load_file(path: str | Path) -> Spot:
    path = Path(path)
    try:
        d = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise SpotError(f"{path}: {exc}") from exc
    where = path.name
    for key in ("name", "title", "status", "what", "placement", "scope", "harness", "profile",
                "ordering", "backpressure", "request_bytes_kind", "coefficients",
                "difference"):
        if key not in d:
            raise SpotError(f"{where}: missing {key!r}")
    if d["request_bytes_kind"] not in REQUEST_BYTES_KINDS:
        raise SpotError(f"{where}: request_bytes_kind {d['request_bytes_kind']!r} not in "
                        f"{REQUEST_BYTES_KINDS}")
    if d["status"] not in SPOT_STATUSES:
        raise SpotError(f"{where}: status {d['status']!r} not in {SPOT_STATUSES}")
    if d["name"] != path.stem:
        raise SpotError(f"{where}: name {d['name']!r} must match the file name")
    coeffs = {k: _coefficient(k, v, where) for k, v in d["coefficients"].items()}
    missing = [k for k in REQUIRED if k not in coeffs]
    if missing:
        raise SpotError(f"{where}: missing coefficient(s) {missing}")
    ops = [k for k in OP_TERMS if k in coeffs]
    if ops and len(ops) != len(OP_TERMS):
        raise SpotError(f"{where}: operation terms come together: {OP_TERMS} (has {ops})")
    if "latency" in coeffs and "in_flight" not in coeffs:
        raise SpotError(f"{where}: latency needs in_flight (the occupancy bound)")
    if d["status"] == "reference" and any(c.ranged for c in coeffs.values()):
        raise SpotError(f"{where}: the reference spot is measured: no ranges")
    diffs = []
    for i, x in enumerate(d["difference"]):
        for key in ("topic", "harness", "spot", "consequence", "source"):
            if not str(x.get(key, "")).strip():
                raise SpotError(f"{where}: difference {i + 1} misses {key!r}")
        diffs.append(Difference(*(str(x[k]) for k in ("topic", "harness", "spot",
                                                         "consequence", "source"))))
    return Spot(name=d["name"], title=d["title"], status=d["status"], what=d["what"].strip(),
                placement=d["placement"].strip(), scope=d["scope"], harness=d["harness"],
                profile=d["profile"], ordering=d["ordering"].strip(),
                backpressure=d["backpressure"].strip(), coefficients=coeffs,
                differences=tuple(diffs), request_bytes_kind=str(d["request_bytes_kind"]),
                not_modelled=tuple(str(s) for s in d.get("not_modelled", ())), path=path)


def available() -> list[str]:
    return sorted(p.stem for p in SPOT_DIR.glob("*.toml"))


_REF = re.compile(r"^([a-z0-9_]+)(?:\[(.*)\])?$")


def parse_ref(ref: str) -> tuple[str, dict[str, float]]:
    """``"hbm3_controller[latency=120,in_flight=32]"`` -> name and pinned coefficients."""
    m = _REF.match(ref.strip())
    if not m:
        raise SpotError(f"bad spot reference {ref!r}; expected NAME or NAME[coef=value,...]")
    over: dict[str, float] = {}
    for part in filter(None, (p.strip() for p in (m.group(2) or "").split(","))):
        if "=" not in part:
            raise SpotError(f"bad override {part!r} in {ref!r}; expected coef=value")
        k, v = part.split("=", 1)
        try:
            over[k.strip()] = float(v)
        except ValueError:
            raise SpotError(f"override {part!r}: a number is expected") from None
    return m.group(1), over


def get(ref: str) -> Spot:
    """The spot named by ``ref`` (``NAME`` or ``NAME[coef=value,...]``)."""
    name, over = parse_ref(ref)
    path = SPOT_DIR / f"{name}.toml"
    if not path.is_file():
        raise SpotError(f"unknown landing spot {name!r}; known: {available()}")
    spot = load_file(path)
    return spot.with_overrides(over) if over else spot


# --- pricing ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Side:
    """One side's measured job, as the harness priced it: ``mix`` is ``[(count, beats)]``
    (the measured mean split over two whole lengths, as request_pricing does)."""

    mix: tuple[tuple[int, int], ...]
    beat_bytes: int
    fixed_cycles: float = 0.0
    op_bytes: float | None = None  # bytes one software operation moves (None: one per request)
    out_bytes: float | None = None  # bytes delivered to consumer (None: falls back to nbytes)

    @property
    def beats(self) -> int:
        return sum(c * b for c, b in self.mix)

    @property
    def nbytes(self) -> int:
        return self.beats * self.beat_bytes


def _to_cycles(v: float, unit: str, mhz: float) -> float:
    if unit == "cycles":
        return v
    if unit == "ns":
        return v * mhz / 1e3
    if unit == "us":
        return v * mhz
    raise SpotError(f"cannot convert {unit} to cycles")


def _bytes_per_cycle(v: float, unit: str, mhz: float) -> float:
    return v if unit == "B/cycle" else v * 1e3 / mhz


def price_job(side: Side, c: Coeffs, units: dict[str, str], *,
              with_fixed: bool = True, variable_burst: bool = False) -> dict[str, Any]:
    """Cycles (at the spot clock), microseconds, delivered fraction of the bandwidth bound,
    and the binding term, for one side's job under coefficient values ``c``.
    ``variable_burst``: ``request_bytes`` is an upper limit (spot ``request_bytes_kind =
    "max"``), so the port moves only the bytes read; otherwise it is a fixed fetch unit and
    each request is rounded up to it."""
    mhz = c["clock_mhz"]
    nbytes = side.nbytes
    req_b = c["request_bytes"]
    n_req = sum(n * max(1, math.ceil(b * side.beat_bytes / req_b)) for n, b in side.mix)
    bus_bytes: int | float = (
        nbytes if variable_burst or req_b <= side.beat_bytes
        else max(float(nbytes), float(n_req) * req_b)
    )
    bpc = _bytes_per_cycle(c["bandwidth"], units["bandwidth"], mhz)
    terms: dict[str, float] = {"port": bus_bytes / bpc if bpc > 0 else math.inf}
    if "latency" in c:
        lat = _to_cycles(c["latency"], units["latency"], mhz)
        terms["occupancy"] = n_req * lat / c["in_flight"]
    if "request_issue" in c:
        terms["request_issue"] = n_req * _to_cycles(c["request_issue"],
                                                    units["request_issue"], mhz)
    n_ops = 0
    if "op_issue" in c:
        op_max = c.get("op_max_bytes", math.inf)
        if side.op_bytes is None:
            n_ops = sum(n * math.ceil(b * side.beat_bytes / op_max) for n, b in side.mix)
        else:
            n_ops = math.ceil(nbytes / min(side.op_bytes, op_max))
        terms["op_issue"] = n_ops * _to_cycles(c["op_issue"], units["op_issue"], mhz)
        lat = _to_cycles(c["latency"], units["latency"], mhz) if "latency" in c else 0.0
        terms["op_occupancy"] = n_ops * (_to_cycles(c["op_latency"], units["op_latency"], mhz)
                                         + lat) / c["ops_in_flight"]
    out_nbytes = float(side.out_bytes) if side.out_bytes is not None else float(nbytes)
    if "consumer_bandwidth" in c:
        cb = _bytes_per_cycle(c["consumer_bandwidth"], units["consumer_bandwidth"], mhz)
        terms["consumer"] = out_nbytes / cb if cb > 0 else math.inf
    # same order of operations as hbm_pricing.price_port, so the reference spot is bit-exact
    mem = terms["port"]
    binding = "port"
    for name, t in terms.items():
        if name != "port" and t >= mem:
            mem, binding = t, name
    mem *= 1.0 + c.get("residual", 0.0)
    job = sum(_to_cycles(v, units[k], mhz) for k, v in c.items() if k.startswith("job_"))
    total = 0.0 + mem
    if job:
        total += job
    if with_fixed:
        total += side.fixed_cycles
    seconds = total / (mhz * 1e6) if total else 0.0
    return {"cycles": total, "time_us": seconds * 1e6, "binding": binding,
            "port_efficiency": nbytes / bpc / total if total else 0.0,
            "spot_requests": n_req, "operations": n_ops, "job_cycles": job,
            "bus_bytes": float(bus_bytes), "out_bytes": out_nbytes}


@dataclass(frozen=True)
class Band:
    low: float
    nominal: float
    high: float
    verdict: str = ""  # for a ratio against the baseline: faster / slower / inconclusive

    def text(self, unit: str = "") -> str:
        u = f" {unit}" if unit else ""
        if self.low == self.high:
            core = f"{self.nominal:.4g}{u}"
        else:
            core = f"{self.nominal:.4g}{u} (band {self.low:.4g} .. {self.high:.4g})"
        if self.verdict == "inconclusive":
            return f"INCONCLUSIVE: band {self.low:.4g} .. {self.high:.4g}{u} contains 1"
        return core


def verdict(low: float, high: float) -> str:
    """For a ratio (baseline time over candidate time): ``faster`` when the whole band is
    above 1, ``slower`` when it is below 1, else ``inconclusive``. Touching 1 is
    inconclusive: the band does not exclude "no difference"."""
    if low > 1.0:
        return "faster"
    if high < 1.0:
        return "slower"
    return "inconclusive"


def _grid(spot: Spot) -> tuple[list[str], list[tuple[float, ...]]]:
    ranged = spot.ranged()
    return [c.name for c in ranged], list(itertools.product(*(c.points for c in ranged)))


def evaluate(spot: Spot, fn: Callable[[Coeffs], dict[str, float]]
             ) -> tuple[dict[str, float], dict[str, tuple[float, float]], dict[str, list]]:
    """Evaluate ``fn`` (coefficients -> named outputs) at the nominal point and over the
    low/nominal/high grid of every ranged coefficient. Returns the nominal outputs, the
    (min, max) of each output over the grid, and, per output, the coefficients ranked by
    the swing they cause alone (the others nominal): ``[(name, low_out, high_out), ...]``.

    The grid includes every corner, so a band is exact when each output is monotone in
    each coefficient; a ``max()`` kink between grid points can hide a more extreme value of
    a ratio, which this does not search for."""
    nominal_c = spot.nominal()
    nominal = fn(nominal_c)
    names, combos = _grid(spot)
    lo = dict.fromkeys(nominal, math.inf)
    hi = dict.fromkeys(nominal, -math.inf)
    for combo in combos or [()]:
        out = fn({**nominal_c, **dict(zip(names, combo, strict=True))})
        for k, v in out.items():
            lo[k], hi[k] = min(lo[k], v), max(hi[k], v)
    swings: dict[str, list] = {k: [] for k in nominal}
    for c in spot.ranged():
        outs = [fn({**nominal_c, c.name: p}) for p in c.points]
        for k in nominal:
            vals = [o[k] for o in outs]
            swings[k].append((c.name, min(vals), max(vals)))
    for k in swings:
        swings[k].sort(key=lambda t: t[2] - t[1], reverse=True)
    return nominal, {k: (lo[k], hi[k]) for k in nominal}, swings


def project_pair(spot: Spot, cand: Side, base: Side | None) -> dict[str, Any]:
    """Price candidate (and baseline) at ``spot``: nominal, band and the ranked swings.
    The two sides share every coefficient at each grid point (one piece of hardware)."""
    units = {k: c.unit for k, c in spot.coefficients.items()}
    var_burst = spot.request_bytes_kind == "max"

    def fn(c: Coeffs) -> dict[str, float]:
        pc = price_job(cand, c, units, variable_burst=var_burst)
        out = {"time_us": pc["time_us"]}
        if base is not None:
            pb = price_job(base, c, units, variable_burst=var_burst)
            out["base_time_us"] = pb["time_us"]
            out["speedup"] = pb["cycles"] / pc["cycles"]
        return out

    nominal, bands, swings = evaluate(spot, fn)
    nom_c = spot.nominal()
    pc = price_job(cand, nom_c, units, variable_burst=var_burst)
    pb = price_job(base, nom_c, units, variable_burst=var_burst) if base is not None else None
    return {"nominal": nominal, "bands": bands, "swings": swings, "cand": pc, "base": pb,
            "cand_no_fixed": price_job(cand, nom_c, units, with_fixed=False,
                                       variable_burst=var_burst),
            "base_no_fixed": (price_job(base, nom_c, units, with_fixed=False,
                                        variable_burst=var_burst)
                              if base is not None else None)}


# --- what a projection record carries ----------------------------------------------------


def contributors(swings: list, n: int = 3) -> list[tuple[str, float, float]]:
    """The ``n`` coefficients whose range moves an output most. A swing below a part in
    10^9 of the output is rounding, not a contribution (a coefficient both sides share
    equally, such as a refresh residual, does not move a ratio)."""
    return [s for s in swings if s[2] - s[1] > 1e-9 * max(abs(s[1]), abs(s[2]), 1e-30)][:n]


def assumed_metrics(spot: Spot) -> dict[str, tuple[float, str]]:
    """``assumed_spot_<coef>`` (nominal) and ``_low`` / ``_high`` for every coefficient: the
    stated-inputs rule of results.md (a spot's coefficients are stated, never measured
    by the study)."""
    out: dict[str, tuple[float, str]] = {}
    for c in spot.coefficients.values():
        unit = c.unit
        out[f"assumed_spot_{c.name}"] = (c.value, unit)
        if c.ranged:
            out[f"assumed_spot_{c.name}_low"] = (float(c.low), unit)  # type: ignore[arg-type]
            out[f"assumed_spot_{c.name}_high"] = (float(c.high), unit)  # type: ignore[arg-type]
    return out


def tools_entries(spot: Spot, swings: dict[str, list], key: str) -> dict[str, str]:
    """What a spot projection adds to ``tools``: the spot, its status, the fidelity, and
    (``spot_band``, JSON) the top contributors to the band of ``key`` and of the time."""
    band_info: dict[str, Any] = {"metric": key}
    for metric in dict.fromkeys((key, "time_us")):
        band_info[metric] = [{"coefficient": n, "low": lo, "high": hi}
                             for n, lo, hi in contributors(swings[metric])]
    return {
        "spot": spot.name,
        "spot_ref": spot.ref,
        "spot_status": spot.status,
        "projection_fidelity": "low",
        "spot_band": json.dumps(band_info, sort_keys=True),
    }


def note_text(spot: Spot, key: str, band_: Band, ranked: list[tuple[str, float, float]]) -> str:
    head = ("PROVISIONAL landing spot" if spot.provisional else "reference landing spot")
    bits = [f"{head} {spot.ref} (fidelity low)"]
    if key == "speedup":
        if band_.verdict == "inconclusive":
            bits.append(f"speedup band {band_.low:.3g} .. {band_.high:.3g} contains 1: "
                        "INCONCLUSIVE (do not quote the nominal)")
        elif band_.low != band_.high:
            bits.append(f"speedup band {band_.low:.3g} .. {band_.high:.3g} "
                        f"({band_.verdict} across the band)")
    elif band_.low != band_.high:
        bits.append(f"time band {band_.low:.4g} .. {band_.high:.4g} us")
    if ranked:
        lead = ", ".join(f"{n} ({lo:.3g} .. {hi:.3g})" for n, lo, hi in ranked)
        bits.append(f"band width led by {lead}")
    elif spot.provisional:
        bits.append("no coefficient carries a range")
    bits.append(f"harness differences: asp project spots --spot {spot.name}")
    return "; ".join(bits)


# --- hooks for readers (the dossier) -----------------------------------------------------


def for_record(rec: dict[str, Any]) -> Spot | None:
    """The spot a projection record was priced at (``tools.spot_ref``), or ``None``."""
    ref = rec.get("tools", {}).get("spot_ref") or rec.get("tools", {}).get("spot")
    if not ref:
        return None
    try:
        return get(ref)
    except SpotError:
        return None


def band(rec: dict[str, Any], metric: str) -> Band | None:
    """``metric``'s band in a record (``<metric>_low`` / ``_high`` beside it). A ratio
    against the baseline (``speedup``, ``end_to_end_speedup``) gets a verdict."""
    m = rec.get("metrics", {})
    if metric not in m:
        return None
    nom = m[metric]["value"]
    lo = m.get(f"{metric}_low", {}).get("value", nom)
    hi = m.get(f"{metric}_high", {}).get("value", nom)
    v = verdict(lo, hi) if metric in RATIO_METRICS else ""
    return Band(lo, nom, hi, v)


RATIO_METRICS = ("speedup", "end_to_end_speedup")


def assumptions(spot: Spot | str) -> list[str]:
    """The sentences a reader prints beside a projection at this spot, in place of (or
    after) the model's own assumptions, which describe the harness profile."""
    s = get(spot) if isinstance(spot, str) else spot
    names = set(s.coefficients)
    terms = ["the port bound (bytes over bandwidth)"]
    if "latency" in names:
        terms.append("an occupancy bound (requests x latency / in_flight)")
    if "request_issue" in names:
        terms.append("serial request generation")
    if "op_issue" in names:
        terms.append("a per-operation issue cost and an operation occupancy bound")
    if "consumer_bandwidth" in names:
        terms.append("the consumer's rate")
    out = [
        f"{'PROVISIONAL' if s.provisional else 'Reference'} landing spot `{s.name}` "
        f"({s.title}); scope priced: {s.scope}.",
        "The job's measured request mix is re-priced as the largest of " + ", ".join(terms)
        + (", times one plus a residual" if "residual" in names else "")
        + (", plus per-job overheads" if any(k.startswith("job_") for k in names) else "")
        + ", plus the unit's own fixed cycles.",
        "The unit is assumed to run at the spot's clock with the cycle counts it had in the "
        "harness.",
        "Every coefficient is stated by the spot file with its source; a ranged coefficient "
        "is taken at its low, nominal and high value and the result is a band; a speedup "
        "band containing 1 is inconclusive.",
    ]
    out += [f"Not modelled: {x}." for x in s.not_modelled]
    return out


def checklist_markdown(spot: Spot | str) -> str:
    """The harness-difference checklist of a spot as a Markdown table, for a dossier to
    print next to a projection at that spot."""
    s = get(spot) if isinstance(spot, str) else spot
    lines = [f"Harness differences to state when projecting to `{s.name}` "
             f"({'PROVISIONAL' if s.provisional else 'reference'} spot):", "",
             "| # | Topic | Harness | At the spot | Consequence for the projection | Source |",
             "|---|---|---|---|---|---|"]
    for i, d in enumerate(s.differences, 1):
        lines.append(f"| {i} | {_cell(d.topic)} | {_cell(d.harness)} | {_cell(d.spot)} | "
                     f"{_cell(d.consequence)} | {_cell(d.source)} |")
    return "\n".join(lines)


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def page_markdown(spot: Spot | str) -> str:
    """The documentation page of a spot (docs/landing-spots/<name>.md is this, generated)."""
    s = get(spot) if isinstance(spot, str) else spot
    tag = "**PROVISIONAL**" if s.provisional else "**Reference (measured)**"
    out = [f"# Landing spot `{s.name}`: {s.title}", "",
           f"{tag}. Generated from `agentsparse/project/spots/{s.name}.toml` by "
           f"`asp project spots --spot {s.name} --markdown`; edit the TOML, not this page.", "",
           s.what, "",
           f"- **Placement:** {s.placement}",
           f"- **Scope priced:** {s.scope}",
           f"- **Nearest harness:** {s.harness}",
           f"- **Profile:** `{s.profile}`",
           "- **Request size:** `request_bytes` is "
           + ("a fixed fetch unit (`atom`): a shorter read is rounded up to it on the port"
              if s.request_bytes_kind == "atom" else
              "an upper limit (`max`): a shorter request moves only its own bytes"),
           f"- **Ordering:** {s.ordering}",
           f"- **Backpressure:** {s.backpressure}", "",
           "## Coefficients", "",
           "| Coefficient | Value | Range | Unit | Status | Source | Range origin | "
           "How to measure |",
           "|---|---|---|---|---|---|---|---|"]
    for c in s.coefficients.values():
        rng = f"{_g(c.low)} .. {_g(c.high)}" if c.ranged else "-"
        out.append(f"| `{c.name}` | {_g(c.value)} | {rng} | {c.unit} | {c.status} | "
                   f"{_cell(c.source)} | {_cell(c.range) or '-'} | {_cell(c.measure) or '-'} |")
    if s.not_modelled:
        out += ["", "## Not modelled", ""] + [f"- {x}" for x in s.not_modelled]
    out += ["", "## Checklist", "", checklist_markdown(s), ""]
    return "\n".join(out)


def describe(spot: Spot | str) -> str:
    return page_markdown(spot)


def all_spots() -> Iterable[Spot]:
    return (get(n) for n in available())
