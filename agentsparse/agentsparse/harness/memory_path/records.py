"""Results of memory-path runs as evidence records (contract ``results.md``, link
``behaviour``): one record per run, the unit's and its baseline's carrying the same
``params``, so ``asp results vs-baseline --metric port_efficiency`` pairs them.

**Labels.** A run's role comes from the harness: ``baseline`` for the pass-through
reference (alone, or paired with a unit's run by ``with_baseline``), ``candidate`` for a
unit's run. An explicit ``role`` / ``variant`` (``asp harness sim`` / ``asp deploy run``
``--role`` / ``--variant``, or ``ASP_ROLE`` / ``ASP_VARIANT``) relabels the **unit's** runs
only: the pass-through stays ``baseline`` with its own variant, so ``--role baseline``
records a study's baseline unit without turning the harness reference into a candidate.

**Memory model.** Every simulation (``sim_rtl``) and estimate (``model``) record names the
memory preset it ran on in ``params["memory"]`` (the estimate: the preset whose pricing
profile priced it; ``tools.estimator`` names the profile), so a candidate pairs with a
baseline of the same preset only and two presets never share a point. Card (``fpga``)
records carry no preset: ``results.fidelity`` pairs a lower tier's ``memory`` points with
the card's (results.md, "Points and pairing").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentsparse import results

from .model.estimate import MEMORY_PROFILE, estimate
from .model.job import Job
from .sim.memory import DEFAULT_MEMORY  # noqa: F401 - the default preset, re-exported

HARNESS = "memory-path"
MEMORY_PARAM = "memory"  # the params key naming the preset of sim_rtl / model records


def harness_params(p: dict[str, Any]) -> dict[str, Any]:
    """The harness parameters of a run that are not the harness's defaults
    (``model/config.py`` ``PARAMS``: request depth ``MAX_OUTSTANDING``, the FIFO depths,
    ``TAG_W``, ``CLK_MHZ``, ...): each is another configuration of the harness, so a run
    with any of them applied names it in its params (once applied but not recorded).
    A run at the defaults adds nothing, so its point is the one recorded before."""
    from .model import config

    return {k: p[k] for k, v in config.PARAMS.items() if k in p and p[k] != v}


def point_params(res: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    """The params of a run: the unit's point knobs, the consumer mode, the harness
    geometry (``BEAT_W``, ``MAX_BURST``) and every other harness parameter the run did not
    take at its default (:func:`harness_params`)."""
    out = {k: v for k, v in res["point"].items() if not isinstance(v, list | dict)}
    out.update(mode=res["mode"], BEAT_W=p["BEAT_W"], MAX_BURST=p["MAX_BURST"])
    out.update(harness_params(p))  # a wide consumer (OUT_BEATS) among them
    if res.get("baseline_ref"):  # a stated baseline is another comparison
        out["baseline_job"] = short_ref(res["baseline_ref"])
    return out


def short_ref(ref: str) -> str:
    """``/abs/model/base.py::f`` -> ``base.py::f`` (records carry no machine path)."""
    return ref.rsplit("/", 1)[-1]


def paired_params(runs: list[dict[str, Any]], p: dict[str, Any],
                  study_params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Params per run; a baseline run that follows its unit's run (``paired_with`` or the
    run order of a ``with_baseline`` point) takes that run's params: the same job through
    the reference unit (results.md, "Points and pairing"). ``study_params`` (study
    parameters a ``--set`` overrode) join every run's params, so points of a study sweep
    stay apart."""
    out: list[dict[str, Any]] = []
    for k, res in enumerate(runs):
        params = {**point_params(res, p), **(study_params or {})}
        if res["role"] == "baseline" and res.get("paired", False) and k:
            params = dict(out[k - 1])
        out.append(params)
    return out


def labels_for(res: dict[str, Any], role: str | None, variant: str | None,
               default_variant: str | None) -> tuple[str, str | None]:
    """``(role, variant)`` of one run's records under the explicit labels (module doc)."""
    if res["role"] == "baseline":  # the pass-through reference keeps its labels
        return "baseline", default_variant
    if variant:
        variant = variant if default_variant is None else f"{variant}+{default_variant}"
    return role or res["role"], variant or default_variant


def run_metrics(res: dict[str, Any], p: dict[str, Any], with_time: bool) -> dict[str, Any]:
    c = res["counters"]
    m: dict[str, Any] = {
        "bit_exact": bool(res["bit_exact"]),
        "port_efficiency": res["port_efficiency"],
        "beats_per_request": res["beats_per_request"],
        "requests": c["requests"],
        "cycles": c["busy_cycles"],
        "bytes_read": c["beats_delivered"] * p["BEAT_BYTES"],
        "gbps": (res["gbps"], "GB/s"),
        "occ_mean": (res["occ_mean"], "requests"),
        "occ_max": (c["occ_max"], "requests"),
        "out_beats": (c["out_beats"], "count"),
    }
    if "protocol_violations" in res:  # a simulation under the protocol monitors
        m["protocol_violations"] = (len(res["protocol_violations"]), "count")
    if with_time:
        m["time_us"] = res["time_us"]
    return m


def record_run(study_dir: str | Path, res: dict[str, Any], params: dict[str, Any],
               p: dict[str, Any], *, tier: str, tools: dict[str, str],
               artifacts: list[str] | None = None, note: str = "",
               role: str | None = None, variant: str | None = None) -> dict[str, Any]:
    """Append one measured run (``sim_rtl`` or ``fpga``) and return the record; ``role`` /
    ``variant`` are the explicit labels (:func:`labels_for`)."""
    extra = ""
    if not res.get("steady_state", True):
        extra += "short run: the request queue's ramp is a visible part of busy_cycles; "
    if not res["bit_exact"]:
        extra += "NOT bit-exact: " + "; ".join(res["mismatches"]) + "; "
    if res.get("protocol_violations"):
        extra += (f"{len(res['protocol_violations'])} protocol violations, first: "
                  f"{res['protocol_violations'][0]}; ")
    if res.get("bit_exact_basis"):  # sink/throttled on the card: checksum-equal only
        extra += f"bit_exact: {res['bit_exact_basis']}; "
    if res.get("baseline_ref") and res["role"] == "baseline":
        extra += (f"baseline stated by the study ({short_ref(res['baseline_ref'])}): "
                  f"{res['counters']['beats_delivered']} beats through mp_passthrough for "
                  "the same delivered information; ")
    if tier != "fpga":  # the memory model is part of the point
        params = {**params, MEMORY_PARAM: run_preset(res)}
    role, variant = labels_for(res, role, variant, None)
    rec = results.record(
        study_dir, link="behaviour", tier=tier, role=role, params=params,
        metrics=run_metrics(res, p, with_time=tier == "fpga"), tools=tools,
        ok=bool(res["bit_exact"]) and not res.get("protocol_violations"), unit=res["unit"],
        harness=HARNESS, artifacts=artifacts,
        variant=variant, note=(extra + note).strip() or None)
    results.append(study_dir, rec)
    return rec


def record_estimate(study_dir: str | Path, job: Job, res: dict[str, Any],
                    params: dict[str, Any], p: dict[str, Any], *, role: str | None = None,
                    variant: str | None = None) -> dict[str, Any] | None:
    """Append the ``model``-tier estimate of a run, where a calibrated profile applies."""
    preset = run_preset(res)
    if preset not in MEMORY_PROFILE:
        return None  # no pricing profile goes with this preset: never price it as another
    est = estimate(job, p, res["mode"], profile=MEMORY_PROFILE[preset])
    if est is None:
        return None
    role, variant = labels_for(res, role, variant, None)
    rec = results.record(
        study_dir, link="behaviour", tier="model", role=role,
        params={**params, MEMORY_PARAM: preset},
        unit=res["unit"], harness=HARNESS, variant=variant,
        metrics={"port_efficiency": est["port_efficiency"],
                 "beats_per_request": est["beats_per_request"],
                 "requests": est["requests"], "cycles": est["cycles"],
                 "gbps": (est["gbps"], "GB/s")},
        tools={"estimator": f"hbm_pricing:{est['profile']}"},
        note=f"request pricing of the golden request list; binding bound: {est['binding']}")
    results.append(study_dir, rec)
    return rec


def run_preset(res: dict[str, Any]) -> str:
    """The memory preset a simulated run ran on (its ``memory_model``)."""
    preset = (res.get("memory_model") or {}).get("preset")
    if not preset:
        raise ValueError("a simulated run without memory_model.preset cannot be recorded: "
                         "its memory model would be unknown")
    return str(preset)


def record_cost(study_dir: str | Path, *, tier: str, metrics: dict[str, Any],
                tools: dict[str, str], params: dict[str, Any], unit: str,
                artifacts: list[str] | None = None, note: str | None = None
                ) -> dict[str, Any]:
    """Append a ``cost`` record of the whole kernel (wrapper plus its units)."""
    rec = results.record(study_dir, link="cost", tier=tier, role="candidate", params=params,
                         metrics=metrics, tools=tools, unit=unit, harness=HARNESS,
                         artifacts=artifacts, note=note)
    results.append(study_dir, rec)
    return rec
