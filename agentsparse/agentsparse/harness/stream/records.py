"""Results of stream-harness runs as evidence records (contract ``results.md``, link
``behaviour``): one record per run; a unit's run and its baseline's carry the same
``params`` (the point's knobs, the traffic and the widths), so ``asp results vs-baseline
--metric in_beats_per_cycle`` pairs them.

**Labels** as in the memory-path harness: the pass-through ``st_passthrough`` is always
``role: baseline``; an explicit ``--role`` / ``--variant`` (or ``ASP_ROLE`` /
``ASP_VARIANT``) relabels the unit's runs only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentsparse import results

HARNESS = "stream"
# The traffic a run is measured under (source and consumer modes, harness contract stream,
# "Traffic"): a workload, never a design point. Each mode's default first: the full-rate
# run that stands for the design point in a table.
TRAFFIC_PARAMS: dict[str, Any] = {"source": "full", "consumer": "sink", "source_pattern": None,
                                  "source_prob": None, "throttle": None, "ready_prob": None}
BEATS_PER_CYCLE = "beats/cycle"


def harness_params(p: dict[str, Any]) -> dict[str, Any]:
    """The stream-harness parameters of a run other than its widths that are not the
    defaults (``CFG_W``, ``CLK_MHZ``): another configuration, named in the params (``CFG_W``
    was once applied but not recorded); at the defaults nothing is added."""
    from .model import config

    return {k: p[k] for k, v in config.PARAMS.items()
            if k not in ("IN_W", "OUT_W") and k in p and p[k] != v}


def point_params(res: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    """The params of a run: the unit's point knobs, the traffic, the widths and the other
    harness parameters not at their defaults (:func:`harness_params`)."""
    out = {k: v for k, v in res["point"].items() if not isinstance(v, list | dict)}
    out.update(res.get("traffic") or {})
    out.update(IN_W=p["IN_W"], OUT_W=p["OUT_W"])
    out.update(harness_params(p))
    return out


def paired_params(runs: list[dict[str, Any]], p: dict[str, Any],
                  study_params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Params per run; a paired baseline run takes its unit run's params (the same job
    through the reference unit, results.md)."""
    out: list[dict[str, Any]] = []
    for k, res in enumerate(runs):
        params = {**point_params(res, p), **(study_params or {})}
        if res.get("paired") and k:
            params = dict(out[k - 1])
        out.append(params)
    return out


NO_MEMORY_MODEL = "none"  # params.memory of a run no memory model took part in (st_top)


def _per_input_beat(c: dict[str, Any]) -> tuple[float, float] | None:
    """(output beats, cycles) per input beat of one run's counts, None without input."""
    n = c.get("in_beats") or 0
    if not n or c.get("out_beats") is None or c.get("cycles") is None:
        return None
    return c["out_beats"] / n, c["cycles"] / n


def _span(vals: list[float], digits: int) -> str:
    lo, hi = min(vals), max(vals)
    f = (lambda v: f"{v:.{digits}f}") if digits else (lambda v: f"{v:g}")
    return f(lo) if round(lo, 2) == round(hi, 2) else f"{f(lo)}-{f(hi)}"


def volume_caveat(cands: list[dict[str, Any]], bases: list[dict[str, Any]],
                  cand: str = "the unit", base: str = "the baseline") -> str:
    """The one rule for "is this baseline comparison like for like" in the stream harness:
    a unit and its baseline (``in_beats``, ``out_beats``, ``cycles`` of each run) that move
    a different number of output beats per input beat (a reducer against st_passthrough
    re-cutting IN_W into OUT_W words), or different input frames, are not; their
    beats-per-cycle ratios then compare the two output ports, not the units. The caveat
    gives the figures per input beat; "" when the volumes agree (harness contract,
    stream, "Baseline")."""
    cs = [x for x in map(_per_input_beat, cands) if x]
    bs = [x for x in map(_per_input_beat, bases) if x]
    if not cs or not bs:
        return ""
    ins_c = {c.get("in_beats") for c in cands}
    ins_b = {b.get("in_beats") for b in bases}
    same_volume = {round(o, 6) for o, _ in cs} == {round(o, 6) for o, _ in bs}
    if same_volume and (ins_c == ins_b or len(cands) > 1 or len(bases) > 1):
        return ""  # input frames compared only one pair at a time
    text = (f"not like for like: per input beat, {cand} gives {_span([o for o, _ in cs], 0)} "
            f"output beat(s) in {_span([k for _, k in cs], 2)} cycles, {base} "
            f"{_span([o for o, _ in bs], 0)} output beat(s) in {_span([k for _, k in bs], 2)} "
            "cycles")
    if same_volume:
        text += (f"; they move different input frames ({'/'.join(map(str, sorted(ins_c)))} "
                 f"and {'/'.join(map(str, sorted(ins_b)))} input beats)")
    return text + ("; the beats-per-cycle ratios against it compare the output volumes, "
                   "not the units (harness contract, stream: Baseline)")


def pairs_caveat(pairs: list[tuple[dict[str, Any], dict[str, Any]]],
                 cand: str = "the unit", base: str = "the baseline") -> str:
    """:func:`volume_caveat` over (unit run, its baseline run) pairs of one point each:
    said once, the figures as ranges over the pairs that are not like for like; "" when
    every pair is."""
    unlike = [(c, b) for c, b in pairs if volume_caveat([c], [b], cand, base)]
    if not unlike:
        return ""
    return (volume_caveat([c for c, _ in unlike], [b for _, b in unlike], cand, base)
            or volume_caveat([unlike[0][0]], [unlike[0][1]], cand, base))


def labels_for(res: dict[str, Any], role: str | None, variant: str | None
               ) -> tuple[str, str | None]:
    if res["role"] == "baseline":
        return "baseline", None
    return role or res["role"], variant


def run_metrics(res: dict[str, Any], with_time: bool) -> dict[str, Any]:
    c = res["counters"]
    m: dict[str, Any] = {
        "bit_exact": bool(res["bit_exact"]),
        "cycles": c["busy_cycles"],
        "in_beats": (c["in_beats"], "count"),
        "out_beats": (c["out_beats"], "count"),
        "in_beats_per_cycle": (res["in_beats_per_cycle"], BEATS_PER_CYCLE),
        "out_beats_per_cycle": (res["out_beats_per_cycle"], BEATS_PER_CYCLE),
        "latency_cycles": c["latency_cycles"],
        "in_stall_cycles": (c["in_stall_cycles"], "cycles"),
        "out_stall_cycles": (c["out_stall_cycles"], "cycles"),
        "protocol_violations": (len(res.get("protocol_violations", [])), "count"),
    }
    if with_time:
        m["time_us"] = res["time_us"]
    return m


def record_run(study_dir: str | Path, res: dict[str, Any], params: dict[str, Any],
               *, tier: str, tools: dict[str, str], artifacts: list[str] | None = None,
               role: str | None = None, variant: str | None = None) -> dict[str, Any]:
    """Append one measured run and return the record."""
    note = ""
    if not res["bit_exact"]:
        note += "NOT bit-exact: " + "; ".join(res["mismatches"]) + "; "
    if res.get("protocol_violations"):
        note += (f"{len(res['protocol_violations'])} protocol violations, first: "
                 f"{res['protocol_violations'][0]}; ")
    if res.get("paired"):
        note += "baseline: the same input frame through st_passthrough; "
    role, variant = labels_for(res, role, variant)
    if tier != "fpga":  # the memory model the simulation ran on (results.md): st_top
        # streams from the bench and runs none, so it names none, never the selected
        # preset
        preset = (res.get("memory_model") or {}).get("preset") or NO_MEMORY_MODEL
        params = {**params, "memory": preset}
    rec = results.record(
        study_dir, link="behaviour", tier=tier, role=role, params=params,
        metrics=run_metrics(res, with_time=tier == "fpga"), tools=tools,
        ok=bool(res["bit_exact"]) and not res.get("protocol_violations"), unit=res["unit"],
        harness=HARNESS, workload=res.get("workload"), artifacts=artifacts, variant=variant,
        note=note.strip() or None)
    results.append(study_dir, rec)
    return rec


def record_cost(study_dir: str | Path, *, metrics: dict[str, Any], tools: dict[str, str],
                params: dict[str, Any], unit: str, role: str = "candidate",
                artifacts: list[str] | None = None, note: str | None = None,
                workload: str = "") -> dict[str, Any]:
    """Append a ``synth_fpga`` cost record of the stream kernel (``workload``: the
    activity source of a power record, results.md)."""
    rec = results.record(study_dir, link="cost", tier="synth_fpga", role=role, params=params,
                         metrics=metrics, tools=tools, unit=unit, harness=HARNESS,
                         artifacts=artifacts, note=note, workload=workload)
    results.append(study_dir, rec)
    return rec


def kernel_params(res: dict[str, Any], st: dict[str, Any], mp: dict[str, Any]
                  ) -> dict[str, Any]:
    """The params of a stream-kernel run (simulation or card, the same keys so the two
    tiers pair): the unit's knobs, frames, source pattern, consumer mode (and throttle
    pattern), the widths."""
    point = res["point"]
    out = {k: v for k, v in point.items() if not k.startswith("st_")
           and not isinstance(v, list | dict)}
    out.setdefault("frames", 1)
    out.setdefault("source_pattern", 0)
    out.update(mode=res["mode"], IN_W=st["IN_W"], OUT_W=st["OUT_W"], BEAT_W=mp["BEAT_W"],
               kernel="st_krnl")
    if res["mode"] == "throttled":
        out["throttle"] = res.get("throttle", 0xAAAAAAAA)
    # the harness parameters either side ran at other than their defaults (CFG_W, the
    # memory path's MAX_BURST, MAX_OUTSTANDING, ...): another kernel configuration
    from agentsparse.harness.memory_path.records import harness_params as mp_harness

    out.update(harness_params(st))
    out.update(mp_harness(mp))
    return out


def kernel_run_record(study_dir: str | Path, res: dict[str, Any], params: dict[str, Any], *,
                      tier: str, tools: dict[str, str], artifacts: list[str] | None = None,
                      role: str | None = None, variant: str | None = None
                      ) -> dict[str, Any]:
    """Append one stream-kernel run: the unit-side coefficients (the status window) and
    the memory-path ones (port efficiency, requests, gbps) of the same job."""
    point = res["point"]
    unit = "st_passthrough" if point.get("st_as_baseline") else point["st_unit"]
    c = res["stream_counters"]
    run = {"unit": unit, "role": res["role"], "paired": res.get("paired", False),
           "point": point, "bit_exact": res["bit_exact"], "mismatches": res["mismatches"],
           "protocol_violations": res.get("protocol_violations", []), "workload": None,
           "counters": c, "in_beats_per_cycle": res["st_in_beats_per_cycle"],
           "out_beats_per_cycle": res["st_out_beats_per_cycle"], "time_us": res["time_us"]}
    note = (f"stream kernel ({res['unit']} behind the memory-path wrapper); "
            f"{res.get('frames', 1)} frame(s); ")
    if not run["bit_exact"]:
        note += "NOT bit-exact: " + "; ".join(run["mismatches"]) + "; "
    if run["paired"]:
        note += "baseline: the same input through the st_passthrough slot; "
    if res.get("bit_exact_basis"):  # sink/throttled on the card: checksum-equal only
        note += f"bit_exact: {res['bit_exact_basis']}; the unit-side status window: checksum; "
    m = run_metrics(run, with_time=tier == "fpga")
    mc = res["counters"]
    m.update(port_efficiency=res["port_efficiency"], beats_per_request=res["beats_per_request"],
             requests=mc["requests"], gbps=(res["gbps"], "GB/s"),
             kernel_cycles=(mc["busy_cycles"], "cycles"),
             kernel_out_beats=(mc["out_beats"], "count"),
             rsp_stall_cycles=(mc["rsp_stall_cycles"], "cycles"))
    r_role, r_variant = labels_for(run, role, variant)
    if tier != "fpga":  # the HBM model the kernel simulation ran on (results.md); without
        # it the record writer refused every kernel-simulation record
        preset = (res.get("memory_model") or {}).get("preset")
        if not preset:
            raise ValueError("a simulated stream-kernel run without memory_model.preset "
                             "cannot be recorded: its memory model would be unknown")
        params = {**params, "memory": str(preset)}
    rec = results.record(
        study_dir, link="behaviour", tier=tier, role=r_role, params=params, metrics=m,
        tools=tools, ok=bool(run["bit_exact"]) and not run["protocol_violations"], unit=unit,
        harness=HARNESS, artifacts=artifacts, variant=r_variant, note=note.strip())
    results.append(study_dir, rec)
    return rec
