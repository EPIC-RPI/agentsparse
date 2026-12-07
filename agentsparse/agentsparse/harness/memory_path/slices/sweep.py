"""The slice-layout sweep: point lists for simulation and the card (``slices/jobs.py``).

Families (``family_of`` names them from the knobs, so records need no extra label):

- ``steady``: one stream, a job of 1024 maximum-length requests cut from back-to-back
  queries; every granule x layout x pages {8, 32, 128} x mix.
- ``streams``: 2, 4, 8 streams taking turns request by request, pages 32, every
  granule x layout x mix.
- ``query``: one query in one job (ramp and tail included): pages 8 to 128 at the even
  mix, and pages 8 and 128 at the 8-bit and 2-bit mixes.
- ``turn``: 4 streams taking turns a slice or a page at a time (pages 32, even mix).
- ``subburst``: granules of 128 and 256 B (one slice below one burst), 1 and 4 streams.
- ``seed``: the even mix at pages 32, 1 and 4 streams, seeds 1 and 2 (selection spread).

- ``control`` (outside the sweep): three earlier card points of the harness's own sweeps,
  run first and last on the card, so a drift of the card against the earlier sweeps, and
  across this run, shows: scattered 4-beat requests (0.687-0.692 on earlier runs), a
  16 KiB stride of 16-beat requests (one bank: 0.717) and four regions on one bank
  (0.947).

``rowtile`` at 4 KiB is ``contig`` and is left out; any two points whose request
sequences are identical (the 2-bit mix reads region 0 only, so ``regions`` and
``regions_skew`` coincide) keep the first. ``repeat`` (card list only) re-runs a fixed
subset at the end for the run-to-run spread; a spec's ``"repeat": 1`` sits outside its
point, so both runs carry the same params.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from . import jobs

JOB_REF = "agentsparse.harness.memory_path.slices.jobs::job"
UNIT = "mp_index_gather"
MIX_ORDER = ("8bit", "high", "even", "low", "2bit")
STEADY_PAGES = (8, 32, 128)
STREAMS = (2, 4, 8)
QUERY_PAGES = (8, 16, 32, 64, 128)
SUBBURST = (128, 256)
FAMILIES = ("steady", "streams", "query", "turn", "subburst", "seed", "control")
CONTROLS = [  # name, job_ref (None: the built-in), point: exactly the earlier card points
    ("scattered4", None, {"pattern": "scattered", "n": 4096, "block_beats": 4, "seed": 1}),
    ("stride16k", None, {"pattern": "strided", "n": 2048, "block_beats": 16, "stride": 32}),
    ("regions4bank", "agentsparse.harness.memory_path.example.bank_jobs::job",
     {"regions": 4, "spacing": 1048576, "block_beats": 16}),
]


def shapes(granules: tuple[int, ...] = jobs.GRANULES) -> list[tuple[str, int]]:
    """(layout, granule) pairs of the sweep, ``rowtile`` at 4 KiB dropped (= contig)."""
    return [(lay, g) for g in granules for lay in jobs.SWEEP_LAYOUTS
            if not (lay == "rowtile" and g == jobs.ROW_BLOCK // jobs.SLICES)]


def spec(point: dict[str, Any], baseline: bool = True) -> dict[str, Any]:
    return {"unit": UNIT, "job_ref": JOB_REF, "point": point, "mode": "sink",
            **({"with_baseline": True} if baseline else {})}


def family_of(point: dict[str, Any]) -> str:
    if int(point.get("queries", 0)):
        return "query"
    if int(point.get("granule", 1024)) < jobs.BURST:
        return "subburst"
    if int(point.get("seed", 0)):
        return "seed"
    if point.get("turn", "request") != "request":
        return "turn"
    return "streams" if int(point.get("streams", 1)) > 1 else "steady"


def key(point: dict[str, Any]) -> str:
    """A point's identity: its knobs, sorted (the job is a function of them)."""
    return json.dumps(point, sort_keys=True)


def _fingerprint(point: dict[str, Any]) -> str:
    pl = jobs.plan(point)
    return hashlib.sha1(json.dumps([pl.block, pl.offsets]).encode()).hexdigest()


def points() -> list[dict[str, Any]]:
    """Every point of the sweep, most informative families first, duplicates dropped."""
    out: list[dict[str, Any]] = []
    for lay, g in shapes():
        for pages in STEADY_PAGES:
            for mix in MIX_ORDER:
                out.append({"layout": lay, "granule": g, "pages": pages, "mix": mix})
    for s in STREAMS:
        for lay, g in shapes():
            for mix in MIX_ORDER:
                out.append({"layout": lay, "granule": g, "pages": 32, "mix": mix,
                            "streams": s})
    for lay, g in shapes():
        for pages in QUERY_PAGES:
            out.append({"layout": lay, "granule": g, "pages": pages, "mix": "even",
                        "queries": 1})
        for mix in ("8bit", "2bit"):
            for pages in (8, 128):
                out.append({"layout": lay, "granule": g, "pages": pages, "mix": mix,
                            "queries": 1})
    for turn in ("slice", "page"):
        for lay, g in shapes():
            out.append({"layout": lay, "granule": g, "pages": 32, "mix": "even",
                        "streams": 4, "turn": turn})
    for s in (1, 4):
        for lay, g in shapes(SUBBURST):
            out.append({"layout": lay, "granule": g, "pages": 32, "mix": "even",
                        "streams": s})
    for seed in (1, 2):
        for s in (1, 4):
            for lay, g in shapes():
                out.append({"layout": lay, "granule": g, "pages": 32, "mix": "even",
                            "streams": s, "seed": seed})
    seen: set[str] = set()
    kept = []
    for pt in out:
        fp = _fingerprint(pt)
        if fp not in seen:
            seen.add(fp)
            kept.append(pt)
    return kept


REPEAT = [  # re-run at the end of the card list: one point per layout and granule
    {"layout": lay, "granule": g, "pages": 32, "mix": "8bit"} for lay, g in shapes()
] + [{"layout": lay, "granule": g, "pages": 32, "mix": "even", "streams": 8}
     for lay, g in shapes()]


def control_specs(repeat: int = 0) -> list[dict[str, Any]]:
    out = []
    for name, ref, pt in CONTROLS:
        s: dict[str, Any] = {"unit": UNIT, "point": pt, "mode": "sink", "control": name}
        if ref:
            s["job_ref"] = ref
        if repeat:
            s["repeat"] = repeat
        out.append(s)
    return out


def card_specs() -> list[dict[str, Any]]:
    """The card list: the controls, every point with its pass-through baseline, the
    repeats, the controls again."""
    pts = points()
    have = {key(p) for p in pts}
    rep = [p for p in REPEAT if key(p) in have]
    return (control_specs() + [spec(p) for p in pts] + [{**spec(p), "repeat": 1} for p in rep]
            + control_specs(repeat=1))


def sim_specs() -> list[dict[str, Any]]:
    """The simulation list: every point; the baseline only where it differs from a plain
    1024-request sequential read (the ``query`` family) or once per volume elsewhere."""
    out = []
    steady_base = False
    for p in points():
        fam = family_of(p)
        base = fam == "query" or (fam == "steady" and not steady_base)
        steady_base = steady_base or fam == "steady"
        out.append(spec(p, baseline=base))
    return control_specs() + out


def pad_points() -> list[dict[str, Any]]:
    """The follow-up list (``points_pad_card.json``): ``contig_pad`` against ``contig`` at
    the points where ``contig`` lost on the card (several streams), every granule, 1 to 8
    streams, the 8-bit / even / 2-bit mixes, pages 32."""
    out = []
    for g in jobs.GRANULES:
        for s in (1, 2, 4, 8):
            for mix in ("8bit", "even", "2bit"):
                pt: dict[str, Any] = {"layout": "contig_pad", "granule": g, "pages": 32,
                                      "mix": mix}
                if s > 1:
                    pt["streams"] = s
                out.append(pt)
    seen: set[str] = set()
    kept = []
    for pt in out:  # a cut job can read the same requests under two mixes
        if (fp := _fingerprint(pt)) not in seen:
            seen.add(fp)
            kept.append(pt)
    return kept


def pad_card_specs() -> list[dict[str, Any]]:
    """The follow-up card list: controls, each ``contig_pad`` point, the matching
    ``contig`` point again (``repeat`` 2: a second run of the first sweep's points), the
    controls again."""
    first = {_fingerprint(p): p for p in reversed(points())}  # the first point kept
    out = control_specs(repeat=2)
    for pt in pad_points():
        out.append(spec(pt))
        # the first sweep dropped points whose job duplicates an earlier one (a cut job
        # can read the same requests under two mixes): repeat the point it kept
        twin = first[_fingerprint({**pt, "layout": "contig"})]
        out.append({**spec(twin), "repeat": 2})
    return out + control_specs(repeat=3)


def spec_key(s: dict[str, Any]) -> str:
    base = f"control:{s['control']}" if s.get("control") else key(s["point"])
    return base + (f"#rep{s['repeat']}" if s.get("repeat") else "")


def spec_family(s: dict[str, Any]) -> str:
    return "control" if s.get("control") else family_of(s["point"])
