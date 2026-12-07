"""``model``-tier estimate of a memory-path run: the unit's golden request list priced by
the HBM request-pricing model (:mod:`agentsparse.estimators.hbm_pricing`).

Applies only where a calibrated profile matches the harness configuration: 256-bit beats
and bursts of at most 16 beats on one pseudo-channel, sink mode (the drain shares the
port; throttled mode is the consumer's limit, not the memory's). Elsewhere it returns
``None`` rather than an uncalibrated number. Each simulation memory preset has its profile
(``MEMORY_PROFILE``): the default ``hbm_u280_banks2`` is priced with
``axi3_hbm_pc_256_banks2``, which reads the request addresses (16 KiB locality, bank
re-opens and their length-dependent busy time; harness README, *Locality and banks* and
*Several streams and banks*); ``hbm_u280`` with ``axi3_hbm_pc_256``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from agentsparse.estimators.hbm_pricing import (
    PROFILES,
    bank_busy_cycles,
    hbm_pricing,
    locality_counts,
)

from .job import Job

# the pricing profile that goes with each simulation memory preset
MEMORY_PROFILE = {"hbm_u280": "axi3_hbm_pc_256", "hbm_u280_banks": "axi3_hbm_pc_256_banks",
                  "hbm_u280_banks2": "axi3_hbm_pc_256_banks2"}
PROFILE = MEMORY_PROFILE["hbm_u280_banks2"]  # the default preset's (records.DEFAULT_MEMORY)


def applies(p: dict[str, Any], mode: str, profile: str = PROFILE) -> bool:
    prof = PROFILES[profile]
    return (mode == "sink" and p["BEAT_BYTES"] == prof["beat_bytes"]
            and p["MAX_BURST"] <= prof["max_burst_beats"])


def estimate(job: Job, p: dict[str, Any], mode: str = "sink",
             profile: str = PROFILE) -> dict[str, Any] | None:
    """Predicted cycles and coefficients for ``job`` (the memory's price of its requests,
    or its output beats where the one-beat-per-cycle sink binds), or ``None`` when no
    calibrated profile applies or the unit states no request list. Always ``estimated``.
    A profile with a bank structure (``axi3_hbm_pc_256_banks``) also reads the request
    addresses."""
    if job.requests is None or not applies(p, mode, profile):
        return None
    prof = PROFILES[profile]
    mix = sorted((count, beats) for beats, count in Counter(b for _, b in job.requests).items())
    in_flight = min(p["MAX_OUTSTANDING"], prof["in_flight_cap"])
    port: dict[str, Any] = {"name": "pc", "requests": mix, "in_flight": in_flight}
    if "bank_cycle" in prof:
        port["local_requests"], port["bank_activations"] = locality_counts(
            list(job.requests), prof)
        if "row_open" in prof:
            port["bank_busy"] = bank_busy_cycles(list(job.requests), prof)
    r = hbm_pricing([{"name": "job", "ports": [port]}], profile=profile,
                    clock_mhz=p["CLK_MHZ"])
    beats = sum(b for _, b in job.requests)
    cycles = r["cycles"]
    binding = r["phases"][0]["ports"][0]["binding"]
    if job.out_beats(p) > cycles:  # the sink takes one OUT_W beat per cycle
        cycles, binding = job.out_beats(p), "consumer (one output beat per cycle)"
    return {
        "cycles": cycles,
        "port_efficiency": beats / cycles if cycles else 0.0,
        "beats_per_request": beats / len(job.requests) if job.requests else 0.0,
        "requests": len(job.requests),
        "gbps": r["gbps_by_port"].get("pc", 0.0),
        "binding": binding,
        "profile": profile,
        "estimated": True,
    }
