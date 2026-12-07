"""``asp project request_pricing`` on stated inputs: a request list, or a stated request
count, priced before any unit exists (tier ``model``).

A projection (``link: projection``) re-prices what a record measured. Before hardware
there is nothing measured: what a study has is the request list its golden model gives for
one job (``[address, beats]`` per request, in issue order) or a stated count. Pricing that
on a calibrated port profile is an analytical estimate of the unit's behaviour, so it is
recorded as ``link: behaviour``, ``tier: model``, ``estimated: true``, with
``tools.estimator = hbm_pricing`` and ``tools.profile`` naming the profile (results.md,
"Conventions": such a record may name its profile instead of ``params.memory``).

- ``--requests FILE`` (repeatable): each file a JSON list of ``[address, beats]``. One file
  is one job; several are several draws of one job (seeds of a random page choice) and
  the record carries the mean of each count, the port efficiency as mean beats over mean
  cycles. The list is priced exactly as ``hbm_pricing.price_port`` prices one port: the
  length mix, and for a banked profile the row hits and the busiest bank's activations
  (:func:`~agentsparse.estimators.hbm_pricing.locality_counts`) and, with ``row_open``,
  its busy cycles (:func:`~agentsparse.estimators.hbm_pricing.bank_busy_cycles`). Metrics:
  ``cycles``, ``port_efficiency``, ``requests``, ``beats_per_request``, ``bytes_read``.
- ``--set requests=N --set beats_per_request=B`` with no record carrying ``requests``: the
  model function on the stated values (the mean split over two whole lengths); the stated
  and default inputs become ``assumed_<name>`` metrics, as in every projection record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentsparse import results

Row = dict[str, Any]


class StatedError(ValueError):
    pass


def read_requests(path: str | Path) -> list[tuple[int, int]]:
    """``[(address, beats), ...]`` from a JSON list of two-element lists."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise StatedError(f"--requests {p}: not a readable JSON file ({exc})") from None
    if not isinstance(raw, list) or not raw:
        raise StatedError(f"--requests {p}: a non-empty JSON list of [address, beats]")
    out: list[tuple[int, int]] = []
    for i, item in enumerate(raw):
        ok = (isinstance(item, list | tuple) and len(item) == 2
              and all(isinstance(v, int) and not isinstance(v, bool) for v in item)
              and item[0] >= 0 and item[1] > 0)
        if not ok:
            raise StatedError(f"--requests {p}: entry {i} is {item!r}, not [address >= 0, "
                              "beats > 0] (integers)")
        out.append((int(item[0]), int(item[1])))
    return out


def price_list(reqs: list[tuple[int, int]], profile: str) -> dict[str, float]:
    """One job's request list on ``profile``: cycles, beats, requests, binding bound."""
    from agentsparse.estimators import hbm_pricing

    if profile not in hbm_pricing.PROFILES:
        raise StatedError(f"unknown profile {profile!r}; known: {sorted(hbm_pricing.PROFILES)}")
    prof = hbm_pricing.PROFILES[profile]
    mix: dict[int, int] = {}
    for _, b in reqs:
        mix[b] = mix.get(b, 0) + 1
    local = acts = 0
    busy = None
    if "banks" in prof:
        local, acts = hbm_pricing.locality_counts(reqs, prof)
        if "row_open" in prof:
            busy = hbm_pricing.bank_busy_cycles(reqs, prof)
    r = hbm_pricing.price_port(sorted((c, b) for b, c in mix.items()), prof,
                               local_requests=local, bank_activations=acts, bank_busy=busy)
    return {"cycles": float(r["cycles"]), "beats": float(sum(b for _, b in reqs)),
            "requests": float(len(reqs)), "binding": r["binding"],
            "beat_bytes": float(prof["beat_bytes"])}


def price_lists(files: list[str | Path], profile: str) -> dict[str, Any]:
    """The mean over the jobs of ``files`` (module docstring)."""
    priced = [price_list(read_requests(f), profile) for f in files]
    n = len(priced)
    cyc = sum(p["cycles"] for p in priced) / n
    beats = sum(p["beats"] for p in priced) / n
    nreq = sum(p["requests"] for p in priced) / n
    return {"metrics": {"cycles": (cyc, "cycles"),
                        "port_efficiency": (beats / cyc if cyc else 0.0, "fraction"),
                        "requests": (nreq, "count"),
                        "beats_per_request": (beats / nreq, "beats"),
                        "bytes_read": (beats * priced[0]["beat_bytes"], "bytes")},
            "binding": sorted({str(p["binding"]) for p in priced}), "jobs": n}


def _cite(root: Path | None, path: str | Path) -> str | None:
    if root is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return None


def record_lists(dest: Path, files: list[str | Path], *, profile: str,
                 params: dict[str, Any], role: str = "candidate", variant: str | None = None,
                 workload: str | None = None, note: str = "") -> Row:
    """The ``behaviour`` / ``model`` record of the request lists ``files`` (not appended)."""
    got = price_lists(files, profile)
    cited = [c for c in (_cite(dest, f) for f in files) if c]
    outside = [str(f) for f in files if _cite(dest, f) is None]
    text = (f"requests of {len(files)} stated list(s) priced by {profile} "
            f"(binding: {', '.join(got['binding'])})"
            + (f"; mean of {got['jobs']} jobs" if got["jobs"] > 1 else "")
            + (f"; lists outside the study: {', '.join(outside)}" if outside else ""))
    return results.record(dest, link="behaviour", tier="model", estimated=True, role=role,
                          params=params, metrics=got["metrics"],
                          tools={"estimator": "hbm_pricing", "profile": profile},
                          variant=variant, workload=workload, artifacts=cited or None,
                          note="; ".join(s for s in (note, text) if s))


def record_stated(dest: Path, values: dict[str, Any], origins: dict[str, str], *,
                  params: dict[str, Any], role: str = "candidate", variant: str | None = None,
                  workload: str | None = None) -> list[Row]:
    """The ``behaviour`` / ``model`` record(s) of ``request_pricing`` on stated values:
    the candidate, and the baseline when ``base_requests`` was stated too."""
    from . import registry

    model = registry.get("request_pricing")
    try:
        result = model.fn(values)
    except (ValueError, KeyError) as exc:
        raise StatedError(str(exc)) from None
    units = {o.name: o.unit for o in model.outputs}
    profile = str(values.get("profile", "axi3_hbm_pc_256"))
    out: list[Row] = []
    sides = [("candidate", result["candidate"])]
    if result.get("baseline"):
        sides.append(("baseline", result["baseline"]))
    for side, outputs in sides:
        metrics: dict[str, Any] = {k: (v if isinstance(v, bool) else float(v),
                                       units.get(k, "1")) for k, v in outputs.items()}
        for inp in model.inputs:
            if inp.text or inp.name not in values or origins.get(inp.name) not in (
                    "stated", "default"):
                continue
            own = inp.name.startswith("base_") == (side == "baseline")
            if own or side == "candidate":
                metrics[f"assumed_{inp.name}"] = (float(values[inp.name]), inp.unit)
        r = role if side == "candidate" else "baseline"
        out.append(results.record(
            dest, link="behaviour", tier="model", estimated=True, role=r, params=params,
            metrics=metrics, tools={"estimator": "hbm_pricing", "profile": profile},
            variant=variant, workload=workload,
            note=f"request_pricing on stated inputs (no record carries them); "
                 f"{result.get('note', '')}".rstrip("; ")))
    return out
