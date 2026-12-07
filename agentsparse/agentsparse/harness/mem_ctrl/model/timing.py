"""DRAM timing sets: data files under ``timing/`` (one TOML per set, every value cited in a
comment), loaded into clock counts.

A set gives the clock (``tck_ps``), whether row and column commands may issue in the same
cycle (``dual_cmd``: HBM has two command buses, DDR5 one), the geometry of one channel
(bank groups, banks per group, rows, transactions per row, transaction bytes) and the
timing constraints, in nanoseconds (``[ns]``, rounded up to whole clocks) or in clocks
(``[ck]``). ``status`` is ``u280`` for the site card's set and ``provisional`` for the
others: their core timings come from simulators or datasheets of other parts, and where
sources disagree both ends of the band ship as two sets (``hbm2_u280`` /
``hbm2_u280_gem5``, ``hbm3_r21`` / ``hbm3_gem5``, ``ddr5_4800_r21`` /
``ddr5_4800_micron``).

The constraint names follow JEDEC usage (and Ramulator 2.1's ``n*`` names without the
``n``): ``CL`` read latency (RD to data), ``CWL`` write latency, ``RCD`` ACT to RD/WR,
``RP`` PRE to ACT, ``RAS`` ACT to PRE, ``RC`` ACT to ACT (one bank), ``RTP`` RD to PRE,
``WR`` write recovery (end of write data to PRE), ``CCD_S``/``CCD_L`` RD to RD in another /
the same bank group, ``RRD_S``/``RRD_L`` ACT to ACT in another / the same bank group,
``FAW`` window holding at most four ACTs, ``WTR_S``/``WTR_L`` end of write data to RD,
``RFC`` REF to ACT, ``REFI`` refresh interval, ``BL`` clocks one transaction occupies the
data bus.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TIMING_DIR = Path(__file__).resolve().parents[1] / "timing"
NAMES = ("BL", "CL", "CWL", "RCD", "RP", "RAS", "RC", "RTP", "WR", "CCD_S", "CCD_L",
         "RRD_S", "RRD_L", "FAW", "WTR_S", "WTR_L", "RFC", "REFI")
GEOMETRY = ("bankgroups", "banks_per_group", "rows", "columns", "tx_bytes")
STATUSES = ("u280", "provisional")


@dataclass(frozen=True)
class TimingSet:
    name: str
    status: str
    description: str
    tck_ps: int
    dual_cmd: bool
    geometry: dict[str, int]
    ck: dict[str, int]  # every constraint in NAMES, in clocks
    source: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def banks(self) -> int:
        return self.geometry["bankgroups"] * self.geometry["banks_per_group"]

    @property
    def peak_gbps(self) -> float:
        """Device peak of one channel: one transaction per ``BL`` clocks."""
        return self.geometry["tx_bytes"] / (self.ck["BL"] * self.tck_ps * 1e-3)

    def ns(self, cycles: float) -> float:
        return cycles * self.tck_ps * 1e-3


def to_clocks(value_ns: float, tck_ps: int) -> int:
    """Nanoseconds rounded up to whole clocks (a constraint is never shortened)."""
    return max(1, math.ceil(round(value_ns * 1000 / tck_ps, 6)))


def names() -> list[str]:
    return sorted(p.stem for p in TIMING_DIR.glob("*.toml"))


def load(name: str) -> TimingSet:
    """The timing set ``name`` (a file stem under ``timing/``, or a path to a TOML file)."""
    path = Path(name) if name.endswith(".toml") else TIMING_DIR / f"{name}.toml"
    if not path.is_file():
        raise ValueError(f"unknown timing set {name!r}: one of {names()}")
    raw = tomllib.loads(path.read_text())
    tck = int(raw["tck_ps"])
    ck: dict[str, int] = {}
    for key, value in raw.get("ns", {}).items():
        ck[key] = to_clocks(float(value), tck)
    for key, value in raw.get("ck", {}).items():
        if key in ck:
            raise ValueError(f"{path.name}: {key} given in both [ns] and [ck]")
        ck[key] = int(value)
    missing = [k for k in NAMES if k not in ck]
    unknown = sorted(set(ck) - set(NAMES))
    if missing or unknown:
        raise ValueError(f"{path.name}: missing {missing}, unknown {unknown}")
    geo = {k: int(raw["geometry"][k]) for k in GEOMETRY}
    ts = TimingSet(name=str(raw["name"]), status=str(raw["status"]),
                   description=str(raw.get("description", "")), tck_ps=tck,
                   dual_cmd=bool(raw["dual_cmd"]), geometry=geo, ck=ck, source=str(path))
    check(ts)
    return ts


def check(ts: TimingSet) -> None:
    """Reject a set the controller and the device model cannot use as stated."""
    if ts.status not in STATUSES:
        raise ValueError(f"{ts.name}: status {ts.status!r} not in {STATUSES}")
    for k in GEOMETRY:
        v = ts.geometry[k]
        if v < 1 or v & (v - 1):
            raise ValueError(f"{ts.name}: geometry {k}={v} must be a power of two")
    if ts.geometry["bankgroups"] < 2:
        raise ValueError(f"{ts.name}: at least two bank groups (the address map splits them)")
    c = ts.ck
    if c["RC"] < c["RAS"] + c["RP"] - 1:
        raise ValueError(f"{ts.name}: RC {c['RC']} < RAS + RP")
    if c["CCD_S"] < c["BL"] or c["CCD_L"] < c["CCD_S"] or c["RRD_L"] < c["RRD_S"]:
        raise ValueError(f"{ts.name}: CCD_S >= BL, CCD_L >= CCD_S, RRD_L >= RRD_S required")
    if c["REFI"] <= c["RFC"]:
        raise ValueError(f"{ts.name}: REFI must exceed RFC")
