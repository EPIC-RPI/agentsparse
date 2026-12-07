"""The shipped landing-spot models (scoping document section 4F).

Each is a pure function of named values; the runner binds those values to records or to
stated settings. Every result is an estimate: these models say what measured coefficients
imply under stated assumptions, they do not measure anything.
"""

from __future__ import annotations

from typing import Any

from .registry import Input, Model, Output, Values, register


def _positive(values: Values, *names: str) -> None:
    for name in names:
        v = values.get(name)
        if v is not None and not v > 0:
            raise ValueError(f"{name} must be positive, got {v}")


def _efficiency(name: str, v: float | None) -> None:
    if v is not None and not 0 < v <= 1.0 + 1e-9:
        raise ValueError(
            f"{name} must be in (0, 1] (delivered beats per cycle over one), got {v}"
        )


# --- memory_bound_stream ---------------------------------------------------------------


def _stream_time_us(nbytes: float, eff: float, channel_gbps: float, channels: float) -> float:
    return nbytes / (eff * channel_gbps * 1e9 * channels) * 1e6


def memory_bound_stream(v: Values) -> dict[str, Any]:
    """Time for the job's bytes at the landing spot's bandwidth, derated by the measured
    port efficiency; the same for the baseline's bytes and efficiency; their ratio."""
    _positive(v, "bytes", "channel_gbps", "channels", "jobs")
    _efficiency("port_efficiency", v["port_efficiency"])
    _efficiency("base_port_efficiency", v.get("base_port_efficiency"))
    scale = v["jobs"]
    t = _stream_time_us(v["bytes"] * scale, v["port_efficiency"], v["channel_gbps"],
                        v["channels"])
    cand = {"time_us": t, "gbps": v["port_efficiency"] * v["channel_gbps"] * v["channels"]}
    base = None
    if v.get("base_bytes") is not None and v.get("base_port_efficiency") is not None:
        tb = _stream_time_us(v["base_bytes"] * scale, v["base_port_efficiency"],
                             v["channel_gbps"], v["channels"])
        base = {"time_us": tb,
                "gbps": v["base_port_efficiency"] * v["channel_gbps"] * v["channels"]}
        cand["speedup"] = tb / t
    return {"candidate": cand, "baseline": base}


register(Model(
    name="memory_bound_stream",
    summary="time and speedup of a memory-bound stream at the landing spot's channel "
            "bandwidth, from the bytes moved and the port efficiency measured in the harness",
    inputs=(
        Input("bytes", "bytes", "bytes the unit reads for one job", metric="bytes_read"),
        Input("port_efficiency", "fraction", "delivered beats per busy cycle (0..1)",
              metric="port_efficiency"),
        Input("base_bytes", "bytes", "bytes the baseline reads for the same job",
              metric="bytes_read", side="baseline", required=False),
        Input("base_port_efficiency", "fraction", "the baseline's port efficiency",
              metric="port_efficiency", side="baseline", required=False),
        Input("channel_gbps", "GB/s", "peak bandwidth of one memory channel at the landing "
              "spot"),
        Input("channels", "count", "channels the traffic is spread over", default=1),
        Input("jobs", "count", "jobs of this size per landing-spot invocation", default=1),
    ),
    outputs=(
        Output("time_us", "us", "time to move the job's bytes", baseline=True),
        Output("gbps", "GB/s", "delivered bandwidth", baseline=True),
        Output("speedup", "x", "baseline time over candidate time"),
    ),
    assumptions=(
        "The landing spot is bandwidth-bound: compute and every other overhead hide behind "
        "the memory traffic.",
        "The port efficiency measured in the harness transfers to the landing spot's port: "
        "the same request shapes meet the same queueing and burst rules there.",
        "Traffic spreads evenly over the stated channels and each channel delivers its "
        "stated peak times that efficiency.",
        "The job's bytes scale linearly with the stated number of jobs.",
    ),
    fn=memory_bound_stream,
))


# --- end_to_end_share ------------------------------------------------------------------


def _amdahl(share: float, unit_speedup: float) -> float:
    return 1.0 / ((1.0 - share) + share / unit_speedup)


def end_to_end_share(v: Values) -> dict[str, Any]:
    """Amdahl: the pipeline speedup when a ``share`` of its time is sped up ``unit_speedup``
    times and the rest is unchanged. When the unit speedup (from a landing-spot projection)
    or the share is a band, the result is a band too: Amdahl is monotone in each, so the
    four corners bound it."""
    _positive(v, "unit_speedup", "unit_speedup_low", "unit_speedup_high")
    share = v["share"]
    for name in ("share", "share_low", "share_high"):
        x = v.get(name)
        if x is not None and not 0 <= x <= 1:
            raise ValueError(f"{name} must be in [0, 1], got {x}")
    e2e = _amdahl(share, v["unit_speedup"])
    cand: dict[str, Any] = {"end_to_end_speedup": e2e, "time_saved": 1.0 - 1.0 / e2e}
    s_lo, s_hi = v.get("share_low", share), v.get("share_high", share)
    u_lo, u_hi = v.get("unit_speedup_low", v["unit_speedup"]), v.get("unit_speedup_high",
                                                                     v["unit_speedup"])
    if not (s_lo <= share <= s_hi and u_lo <= v["unit_speedup"] <= u_hi):
        raise ValueError("a band needs low <= nominal <= high (share and unit_speedup)")
    note = ""
    if (s_lo, s_hi, u_lo, u_hi) != (share, share, v["unit_speedup"], v["unit_speedup"]):
        corners = [_amdahl(s, u) for s in (s_lo, s_hi) for u in (u_lo, u_hi)]
        lo, hi = min(corners), max(corners)
        cand.update(end_to_end_speedup_low=lo, end_to_end_speedup_high=hi)
        inconclusive = lo <= 1.0 <= hi
        cand["inconclusive"] = inconclusive
        note = (f"end-to-end band {lo:.3g} .. {hi:.3g}"
                + (" contains 1: INCONCLUSIVE (do not quote the nominal)" if inconclusive
                   else ""))
    return {"candidate": cand, "baseline": None, "note": note}


register(Model(
    name="end_to_end_share",
    summary="Amdahl's law: what a unit speedup means for the whole pipeline, given the "
            "share of the pipeline's time the unit affects",
    inputs=(
        Input("unit_speedup", "x", "speedup of the part the unit affects (from a "
              "projection, or stated)", metric="speedup"),
        Input("share", "fraction", "share of the pipeline's time that part takes (0..1)",
              metric="share"),
        Input("unit_speedup_low", "x", "low end of the unit speedup's band (a landing-spot "
              "projection records it)", metric="speedup_low", required=False),
        Input("unit_speedup_high", "x", "high end of the unit speedup's band",
              metric="speedup_high", required=False),
        Input("share_low", "fraction", "low end of the share, when it is uncertain",
              required=False),
        Input("share_high", "fraction", "high end of the share", required=False),
    ),
    outputs=(
        Output("end_to_end_speedup", "x", "whole-pipeline speedup"),
        Output("time_saved", "fraction", "fraction of the pipeline's time saved "
               "(negative: time added)"),
        Output("end_to_end_speedup_low", "x", "low end of the whole-pipeline speedup band"),
        Output("end_to_end_speedup_high", "x", "high end of the band"),
        Output("inconclusive", "bool", "the end-to-end band contains 1"),
    ),
    assumptions=(
        "The rest of the pipeline is unchanged and does not overlap with the affected part.",
        "The share is measured or stated for the same workload and sizes as the unit "
        "speedup.",
    ),
    fn=end_to_end_share,
    links=("projection", "behaviour"),
))


# --- request_pricing -------------------------------------------------------------------


def _mix(requests: float, beats_per_request: float) -> list[tuple[int, int]]:
    """An integer request list with ``requests`` requests and (rounded) ``requests x
    beats_per_request`` beats: the measured mean, split over two adjacent lengths."""
    n = round(requests)
    if n <= 0:
        raise ValueError(f"requests must be positive, got {requests}")
    total = round(requests * beats_per_request)
    lo = max(total // n, 1)
    n_hi = max(total - lo * n, 0)
    return [(c, b) for c, b in ((n - n_hi, lo), (n_hi, lo + 1)) if c > 0]


def _fixed(v: Values, side: str) -> float:
    """Non-overlapped cycles of one side: its own ``fixed_cycles_<side>`` (stated, or from
    the record metric ``fixed_from`` names), else the shared ``fixed_cycles``."""
    own = v.get(f"fixed_cycles_{side}")
    value = float(v["fixed_cycles"] if own is None else own)
    if value < 0:
        raise ValueError(f"fixed cycles of the {side} must not be negative, got {value}")
    return value


def request_pricing(v: Values) -> dict[str, Any]:
    """Price the measured request mix on a calibrated memory-port profile
    (:mod:`agentsparse.estimators.hbm_pricing`), plus each side's non-overlapped cycles."""
    from agentsparse.estimators import hbm_pricing  # registers the estimator

    profile = str(v["profile"])
    if profile not in hbm_pricing.PROFILES:
        raise ValueError(f"unknown profile {profile!r}; known: {sorted(hbm_pricing.PROFILES)}")
    prof = hbm_pricing.PROFILES[profile]
    if v.get("spot"):
        return _request_pricing_at_spot(v, prof)
    has_base = v.get("base_requests") is not None and v.get("base_beats_per_request") is not None
    if "banks" in prof:
        if v.get("local_requests") is None or v.get("bank_activations") is None:
            raise ValueError(
                f"profile {profile!r} requires row-locality and bank-activation counts "
                "(local_requests and bank_activations, or record metrics row_hits and "
                "bank_activations, the busiest bank's row openings; the simulator's "
                "all-bank `activations` counter is not that count); use "
                "profile='axi3_hbm_pc_256' for aggregate-only records or "
                "memory_path.model.estimate for address-trace pricing"
            )
        if has_base and (v.get("base_local_requests") is None
                         or v.get("base_bank_activations") is None):
            raise ValueError(
                f"profile {profile!r} requires baseline locality and bank-activation counts "
                "(base_local_requests and base_bank_activations, or baseline metrics row_hits "
                "and bank_activations); use profile='axi3_hbm_pc_256' for aggregate-only "
                "records"
            )

    def price(requests: float, bpr: float, fixed: float, *,
              local: float | None = None, acts: float | None = None,
              busy: float | None = None) -> tuple[dict[str, float], str]:
        port: dict[str, Any] = {
            "name": "port",
            "requests": _mix(requests, bpr),
            "in_flight": int(v["in_flight"]) if v.get("in_flight") else None,
        }
        if local is not None:
            port["local_requests"] = round(local)
        if acts is not None:
            port["bank_activations"] = round(acts)
        if busy is not None:
            port["bank_busy"] = float(busy)
        r = hbm_pricing.hbm_pricing([{"name": "stream", "ports": [port]}], profile=profile,
                                    fixed_cycles=fixed, clock_mhz=v.get("clock_mhz"))
        p = r["phases"][0]["ports"][0]
        return ({"cycles": r["cycles"], "time_us": r["us"],
                 "port_efficiency": p["beats"] / r["cycles"] if r["cycles"] else 0.0},
                p["binding"])

    fixed_c = _fixed(v, "candidate")
    cand, bind = price(v["requests"], v["beats_per_request"], fixed_c,
                       local=v.get("local_requests"), acts=v.get("bank_activations"),
                       busy=v.get("bank_busy"))
    note = f"profile {profile}; binding bound: candidate {bind}"
    if fixed_c:
        cand["fixed_share"] = fixed_c / cand["cycles"]
    base = None
    if has_base:
        fixed_b = _fixed(v, "baseline")
        base, bbind = price(v["base_requests"], v["base_beats_per_request"], fixed_b,
                            local=v.get("base_local_requests"),
                            acts=v.get("base_bank_activations"),
                            busy=v.get("base_bank_busy"))
        cand["speedup"] = base["cycles"] / cand["cycles"]
        if fixed_c or fixed_b:
            free, _ = price(v["requests"], v["beats_per_request"], 0.0,
                            local=v.get("local_requests"), acts=v.get("bank_activations"),
                            busy=v.get("bank_busy"))
            base_free, _ = price(v["base_requests"], v["base_beats_per_request"], 0.0,
                                 local=v.get("base_local_requests"),
                                 acts=v.get("base_bank_activations"),
                                 busy=v.get("base_bank_busy"))
            cand["speedup_no_fixed"] = base_free["cycles"] / free["cycles"]
        note += f", baseline {bbind}"
        if fixed_c != fixed_b:
            note += f"; fixed cycles candidate {fixed_c:g}, baseline {fixed_b:g}"
    return {"candidate": cand, "baseline": base, "note": note}


def _request_pricing_at_spot(v: Values, harness_profile: dict[str, Any]) -> dict[str, Any]:
    """The measured request mix re-priced at a landing spot (:mod:`.landing`): the job's
    bytes, the spot's request granularity, cost, concurrency and overheads, every ranged
    coefficient propagated to a band (low, nominal, high)."""
    from . import landing

    for name in ("in_flight", "clock_mhz"):
        if v.get(name) is not None:
            raise ValueError(f"with a spot, {name} is the spot's coefficient: pin it as "
                             f"--spot NAME[{name}=VALUE], not --set {name}")
    try:
        spot = landing.get(str(v["spot"]))
    except landing.SpotError as exc:
        raise ValueError(str(exc)) from None
    beat = int(harness_profile["beat_bytes"])
    cand = landing.Side(tuple(_mix(v["requests"], v["beats_per_request"])), beat,
                        _fixed(v, "candidate"), v.get("op_bytes"), v.get("out_bytes"))
    base = None
    if v.get("base_requests") is not None and v.get("base_beats_per_request") is not None:
        base = landing.Side(tuple(_mix(v["base_requests"], v["base_beats_per_request"])), beat,
                            _fixed(v, "baseline"), v.get("base_op_bytes"),
                            v.get("base_out_bytes"))
    if ("consumer_bandwidth" in spot.coefficients and base is not None
            and (cand.out_bytes is None) != (base.out_bytes is None)):
        have, lack = (("candidate", "baseline") if cand.out_bytes is not None
                      else ("baseline", "candidate"))
        raise ValueError(
            f"spot {spot.name} prices a consumer term on out_bytes, which only the {have} "
            f"has (stated or from out_beats); the {lack} would be priced on its bytes read "
            "instead, which makes up a ratio: state both (--set out_bytes=... "
            "base_out_bytes=...) or neither")
    r = landing.project_pair(spot, cand, base)
    nom, bands = r["nominal"], r["bands"]
    pc, pb = r["cand"], r["base"]
    out: dict[str, Any] = {
        "cycles": pc["cycles"], "time_us": pc["time_us"],
        "time_us_low": bands["time_us"][0], "time_us_high": bands["time_us"][1],
        "port_efficiency": pc["port_efficiency"], "spot_requests": float(pc["spot_requests"]),
        "bus_bytes": float(pc["bus_bytes"]),
    }
    if pc["operations"]:
        out["operations"] = float(pc["operations"])
    if cand.fixed_cycles:
        out["fixed_share"] = cand.fixed_cycles / pc["cycles"]
    key = "time_us"
    base_out = None
    if base is not None and pb is not None:
        key = "speedup"
        lo, hi = bands["speedup"]
        out.update(speedup=nom["speedup"], speedup_low=lo, speedup_high=hi,
                   inconclusive=landing.verdict(lo, hi) == "inconclusive")
        if cand.fixed_cycles or base.fixed_cycles:
            out["speedup_no_fixed"] = r["base_no_fixed"]["cycles"] / r["cand_no_fixed"]["cycles"]
        base_out = {"cycles": pb["cycles"], "time_us": pb["time_us"],
                    "time_us_low": bands["base_time_us"][0],
                    "time_us_high": bands["base_time_us"][1],
                    "port_efficiency": pb["port_efficiency"],
                    "spot_requests": float(pb["spot_requests"]),
                    "bus_bytes": float(pb["bus_bytes"])}
        if pb["operations"]:
            base_out["operations"] = float(pb["operations"])
    ranked = landing.contributors(r["swings"][key])
    b = landing.Band(bands[key][0], nom[key], bands[key][1],
                     landing.verdict(*bands[key]) if key == "speedup" else "")
    note = landing.note_text(spot, key, b, ranked)
    note += f"; binding bound: candidate {pc['binding']}"
    if pb is not None:
        note += f", baseline {pb['binding']}"
    if "consumer_bandwidth" in spot.coefficients and cand.out_bytes is None:
        note += ("; consumer_bandwidth priced on the bytes read (no out_bytes on either side: "
                 "right only for a unit whose output equals its input)")
    return {"candidate": out, "baseline": base_out, "note": note,
            "assumed": landing.assumed_metrics(spot),
            "tools": landing.tools_entries(spot, r["swings"], key)}


register(Model(
    name="request_pricing",
    summary="cycles and port efficiency of the measured request mix on a calibrated "
            "memory-port profile (hbm_pricing), plus each side's non-overlapped cycles",
    inputs=(
        Input("requests", "count", "read requests the unit issued for one job",
              metric="requests"),
        Input("beats_per_request", "beats", "mean beats per request",
              metric="beats_per_request"),
        Input("base_requests", "count", "requests the baseline issued", metric="requests",
              side="baseline", required=False),
        Input("base_beats_per_request", "beats", "the baseline's mean beats per "
              "request", metric="beats_per_request", side="baseline", required=False),
        Input("profile", "text", "memory-port profile (hbm_pricing.PROFILES)",
              default="axi3_hbm_pc_256", text=True),
        Input("in_flight", "count", "requests kept in flight (default: the profile's)",
              required=False),
        Input("fixed_cycles", "cycles", "non-overlapped kernel time added to both sides "
              "(shorthand when the two sides pay the same)", default=0),
        Input("fixed_from", "text", "record metric that supplies each side's fixed cycles "
              "(for example latency_cycles, or a selector's preamble_cycles); empty: none",
              default="", text=True),
        Input("fixed_cycles_candidate", "cycles", "non-overlapped cycles only the candidate "
              "pays (a selector's first pass); wins over fixed_cycles", metric="$fixed_from",
              required=False),
        Input("fixed_cycles_baseline", "cycles", "non-overlapped cycles of the baseline; "
              "wins over fixed_cycles", metric="$fixed_from", side="baseline",
              required=False),
        Input("clock_mhz", "MHz", "clock (default: the profile's)", required=False),
        Input("spot", "text", "landing spot to re-price the job at (`asp project spots`): "
              "NAME or NAME[coef=value,...]; empty: the harness profile itself", default="",
              text=True),
        Input("op_bytes", "bytes", "with a spot that has per-operation costs (copies, "
              "descriptors): bytes one operation moves, i.e. the contiguous run of the "
              "candidate's job (default: one operation per harness request)",
              metric="op_bytes", required=False),
        Input("base_op_bytes", "bytes", "the same for the baseline", metric="op_bytes",
              side="baseline", required=False),
        Input("out_bytes", "bytes", "with a spot that has consumer_bandwidth: output bytes "
              "delivered to the consumer (default: out_beats x beat_bytes when recorded, "
              "else bytes read); a pair needs it on both sides or neither",
              metric="out_bytes", required=False),
        Input("base_out_bytes", "bytes", "the same for the baseline", metric="out_bytes",
              side="baseline", required=False),
        Input("local_requests", "count", "for banked profiles (axi3_hbm_pc_256_banks*): "
              "requests hitting the previous 16 KiB row", metric="row_hits", required=False),
        Input("bank_activations", "count", "for banked profiles: row activations on the "
              "busiest bank (not the simulator's all-bank `activations` counter)",
              metric="bank_activations", required=False),
        Input("bank_busy", "cycles", "for axi3_hbm_pc_256_banks2: summed busy cycles of the "
              "busiest bank", metric="bank_busy_cycles", required=False),
        Input("base_local_requests", "count", "the baseline's row-hit requests",
              metric="row_hits", side="baseline", required=False),
        Input("base_bank_activations", "count", "the baseline's busiest-bank row activations",
              metric="bank_activations", side="baseline", required=False),
        Input("base_bank_busy", "cycles", "the baseline's busiest-bank busy cycles",
              metric="bank_busy_cycles", side="baseline", required=False),
    ),
    outputs=(
        Output("cycles", "cycles", "cycles for the job's requests and fixed cycles (with a "
               "spot: at the spot's clock, nominal coefficients)", baseline=True),
        Output("time_us", "us", "the same in microseconds", baseline=True),
        Output("port_efficiency", "fraction", "delivered beats per cycle (with a spot: "
               "delivered bytes over the spot's bandwidth bound)", baseline=True),
        Output("speedup", "x", "baseline cycles over candidate cycles"),
        Output("speedup_no_fixed", "x", "the same with both sides' fixed cycles at zero "
               "(what the fixed cycles take back)"),
        Output("fixed_share", "fraction", "share of the candidate's cycles that are fixed"),
        Output("time_us_low", "us", "spot only: lowest time over the coefficient ranges",
               baseline=True),
        Output("time_us_high", "us", "spot only: highest time over the coefficient ranges",
               baseline=True),
        Output("speedup_low", "x", "spot only: lowest speedup over the coefficient ranges "
               "(both sides at the same coefficients)"),
        Output("speedup_high", "x", "spot only: highest speedup over the ranges"),
        Output("inconclusive", "bool", "spot only: the speedup band contains 1, so the "
               "projection cannot say faster or slower"),
        Output("spot_requests", "count", "spot only: memory requests at the spot's "
               "granularity", baseline=True),
        Output("bus_bytes", "bytes", "spot only: bytes transferred on the spot's memory port "
               "after request_bytes granule rounding", baseline=True),
        Output("operations", "count", "spot only: software operations (copies, "
               "descriptors) the job needs", baseline=True),
    ),
    assumptions=(
        "The memory port behaves like the named calibrated profile (its round trip, "
        "in-flight cap, burst limit and per-request cost).",
        "The measured mean beats per request stands for the real length distribution "
        "(it is split over the two nearest whole lengths).",
        "The job is one phase on one port; nothing but each side's fixed cycles (stated or "
        "from its record) is added to the memory time, and those do not overlap it.",
    ),
    fn=request_pricing,
    checks=("cycles", "port_efficiency"),
))


# --- area_overhead ---------------------------------------------------------------------


def area_overhead(v: Values) -> dict[str, Any]:
    """The unit's area as a fraction of a stated reference block; the same for the
    baseline, and the difference between the two."""
    _positive(v, "ref_area")
    cand: dict[str, float] = {"overhead": v["area"] / v["ref_area"]}
    base = None
    if v.get("base_area") is not None:
        base = {"overhead": v["base_area"] / v["ref_area"]}
        cand["delta_overhead"] = (v["area"] - v["base_area"]) / v["ref_area"]
    return {"candidate": cand, "baseline": base,
            "note": f"{v['metric']} against reference block {v['ref_name']!s}"}


register(Model(
    name="area_overhead",
    summary="the unit's area (or LUTs) as a fraction of a stated reference block",
    inputs=(
        Input("metric", "text", "cost metric to use: area_um2 (ASAP7) or lut, ff, ... "
              "(FPGA)", default="area_um2", text=True),
        Input("area", "metric's unit", "the unit's cost in that metric", metric="$metric"),
        Input("base_area", "metric's unit", "the baseline's cost in that metric",
              metric="$metric", side="baseline", required=False),
        Input("ref_area", "metric's unit", "the reference block's cost in the same metric "
              "and technology"),
        Input("ref_name", "text", "what the reference block is", default="reference block",
              text=True),
    ),
    outputs=(
        Output("overhead", "fraction", "unit cost over reference cost", baseline=True),
        Output("delta_overhead", "fraction", "(unit - baseline) over reference"),
    ),
    assumptions=(
        "The reference block's cost is stated in the same metric, technology and corner "
        "as the unit's.",
        "The unit is added beside the reference block, so overheads add; shared logic is "
        "not subtracted.",
    ),
    fn=area_overhead,
    links=("cost",),
))
