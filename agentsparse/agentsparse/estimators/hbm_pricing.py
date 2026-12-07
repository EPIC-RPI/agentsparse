"""``hbm_pricing`` — one T0 request-pricing model for HBM read streams on the Alveo U280.

The question it answers: given the *requests* a kernel issues (how many, how many beats
each, how many kept in flight, on which ports, in which order), how long does the memory
system take at 300 MHz — before any bitstream exists. Two measured sources calibrate it;
both are kept, as profiles, because a raw AXI read master and a Vitis ``m_axi`` adapter do
not price a request the same way:

``axi3_hbm_pc_256`` — an RTL AXI3 read master on one HBM pseudo-channel, 256-bit beats,
bursts of at most 16 beats, sink-mode silicon at 300 MHz (earlier unpublished in-house
measurements on this card, 2026: a fetch engine reading 32 768 vectors per run). Its
tier-map run-length sweep gives, per run length, the requests issued and the port
efficiency delivered:

    run length 1:  20 768 requests, 2.76 beats/request -> 54.5 %
    run length 4:   6 201 requests, 9.25 beats/request -> 95.5 %
    run length 8:   4 275 requests, 13.4 beats/request -> 99.6 %
    run length 32:  3 698 requests, 15.5 beats/request -> 98.5 %

and the platform's HBM port was observed to accept at most 17 outstanding read bursts
whatever the master's credit depth. 17 bursts x 2.76 beats over one round trip = 0.545
beats/cycle -> the round trip is 86 cycles (287 ns), the one fitted constant. The model
is therefore two bounds: the port (one beat per cycle) and occupancy (``in_flight``
requests per ``latency_cycles``), the larger of the two winning per port, times a small
residual (``residual``: DRAM page/refresh effects, 2 % here).

``vitis_maxi_512`` — the attention accelerator's Vitis HLS kernels (512-bit ``m_axi`` ports,
``max_read_burst_length 64``, 16 outstanding), silicon at 300 MHz on the same card. There
the per-request cost is not explained by the port and occupancy bounds alone: the adapter
and the kernel's own request scheduling add a length-dependent cost. Measured per request
(cycles, from the differences between silicon points of the SparQ kernels, 2026-09-07/08):
a 2-beat row read ~4.4 cycles (2.2x its beats), a 4-beat tile ~13.7 (3.4x), a 16-beat tile
~30 (1.9x), a 64-beat burst ~107 (1.68x cosim, the dense pass) and a whole-pass inferred
burst of 8 192 beats ~1.5x its beats. The profile carries that table and interpolates in
beats; ``in_flight`` scales the cost when fewer requests are kept ahead than the
calibration's 16 (the PREFETCH effect: 4 -> 8 saturated 16-beat runs, 8 -> 16 was flat).
Reproduction: 13 SparQ points within 7 %, 10 block-mode points within 4 %, the dense Part 1
point within 4 %, each with one fixed (non-memory) term fitted from one point of its kernel
mode (``tests/fixtures/hbm_pricing_silicon.json``).

Inputs describe *phases* executed one after another; within a phase, *ports* run in
parallel (the K and V pseudo-channels), each with a list of ``(count, beats)`` request
groups. ``fixed_cycles`` is whatever the kernel does that the memory does not overlap
(a selector, a softmax) and must come from the kernel's own cosim or measurement — this
model prices memory only. Outputs are cycles, microseconds, delivered GB/s per port and
which bound was binding, all ``estimated``.
"""

from __future__ import annotations

from typing import Any

from agentsparse.estimate import cost_model
from agentsparse.hwtools.sim import U280_BANK_MAP

PROFILES: dict[str, dict[str, Any]] = {
    "axi3_hbm_pc_256": {
        "beat_bytes": 32,
        "clock_mhz": 300,
        "latency_cycles": 86,
        "in_flight_cap": 17,
        "in_flight_default": 17,
        "max_burst_beats": 16,
        "residual": 0.02,
        "source": "earlier unpublished in-house measurements on this card: a fetch "
                  "engine's run-length sweep on the U280 (sink mode, 32k vectors, "
                  "300 MHz, 2026-07): 54.5 / 95.5 / 99.6 / 98.5 % at run length 1 / 4 / 8 / 32; "
                  "occ_max 17 at every setting",
    },
    # The same port with the DRAM's bank structure (calibrated 2026-11-20 on the memory-path
    # example's card sweep; harness memory_path/README.md, *Locality*): a request in the
    # same 16 KiB row as the previous one is served ``row_hit_saving`` cycles sooner, and
    # one bank (1 KiB pages, 16 banks) opens a new row at most once per ``bank_cycle``.
    # Needs the per-port ``local_requests`` and ``bank_activations`` (see
    # ``locality_counts``); ``latency_cycles`` and ``row_hit_saving`` fitted on one point
    # each, ``bank_cycle`` shared with the simulation preset.
    "axi3_hbm_pc_256_banks": {
        "beat_bytes": 32,
        "clock_mhz": 300,
        "latency_cycles": 98.6,  # fitted: scattered 4-beat blocks (seed 1)
        "in_flight_cap": 17,
        "in_flight_default": 17,
        "max_burst_beats": 16,
        "residual": 0.0,
        "row_hit_saving": 21.0,  # fitted: stride-2 4-beat blocks
        "bank_cycle": 16,  # from 16 KiB strides, as the simulation preset
        "row_bytes": U280_BANK_MAP["row_bytes"],  # the card file's bank map (hwtools.sim)
        "bank_page_bytes": U280_BANK_MAP["bank_page_bytes"],
        "banks": U280_BANK_MAP["banks"],
        "source": "memory-path example on the U280 (2026-11-20, sink mode, 300 MHz): "
                  "latency fitted on scattered 4-beat blocks, row_hit_saving on stride-2 "
                  "4-beat blocks, bank_cycle from 16 KiB strides; 40 points held out",
    },
    # axi3_hbm_pc_256_banks plus the simulation preset hbm_u280_banks2's bank busy time: a
    # re-opened bank is held max(bank_cycle, row_open + beats x dram_beat) cycles, so the
    # bank bound is the busiest bank's summed busy time (``locality_counts``'s third value).
    # row_open and dram_beat are the preset's (fitted there on two single-bank points, and
    # the pseudo-channel / port bandwidth ratio), not refitted here (harness memory_path
    # README, *Several streams and banks*).
    "axi3_hbm_pc_256_banks2": {
        "beat_bytes": 32,
        "clock_mhz": 300,
        "latency_cycles": 98.6,
        "in_flight_cap": 17,
        "in_flight_default": 17,
        "max_burst_beats": 16,
        "residual": 0.0,
        "row_hit_saving": 21.0,
        "bank_cycle": 16,
        "row_open": 11.3,
        "dram_beat": 2 / 3,
        "row_bytes": U280_BANK_MAP["row_bytes"],
        "bank_page_bytes": U280_BANK_MAP["bank_page_bytes"],
        "banks": U280_BANK_MAP["banks"],
        "source": "axi3_hbm_pc_256_banks plus the bank busy time of the simulation preset "
                  "hbm_u280_banks2 (row_open fitted on the memory-path bank sweep, 16 KiB "
                  "stride 8- and 16-beat, U280, 2026-11-20)",
    },
    "vitis_maxi_512": {
        "beat_bytes": 64,
        "clock_mhz": 300,
        # cycles per request by request length in beats, at 16 requests in flight
        "request_cost": {2: 4.4, 4: 13.7, 16: 30.0, 64: 107.0, 8192: 12288.0},
        "in_flight_default": 16,
        "residual": 0.0,
        "source": "attention accelerator silicon (earlier unpublished in-house measurements "
                  "on this card, HLS kernel sweeps 2026-09-05..08): "
                  "dense 64-beat bursts 1.68x cosim; 16-beat tiles 1.9x; 2-beat row reads 2.2x",
    },
}


def _interp_cost(table: dict[int, float], beats: int) -> float:
    """Piecewise-linear cycles-per-request in ``beats`` between the calibrated lengths;
    below the smallest length the cost is the smallest length's (a request is a request),
    above the largest it grows one cycle per beat."""
    keys = sorted(table)
    if beats <= keys[0]:
        return table[keys[0]]
    for lo, hi in zip(keys, keys[1:], strict=False):
        if lo <= beats <= hi:
            f = (beats - lo) / (hi - lo)
            return table[lo] + f * (table[hi] - table[lo])
    return table[keys[-1]] + (beats - keys[-1])


def locality_counts(requests: list[tuple[int, int]], profile: dict[str, Any]
                    ) -> tuple[int, int]:
    """For a profile with a bank structure: from one port's ``[(byte address, beats), ...]``
    in issue order, the requests in the same ``row_bytes`` row as the previous request,
    and the row openings of the busiest bank (``bank_page_bytes`` pages, ``banks``
    banks, row = address // (page x banks))."""
    local, acts, _ = _bank_walk(requests, profile)
    return local, acts


def bank_busy_cycles(requests: list[tuple[int, int]], profile: dict[str, Any]) -> float:
    """For a profile with ``row_open``: the busiest bank's summed busy time, each re-open
    holding it ``max(bank_cycle, row_open + beats x dram_beat)`` (``beats`` = the
    request's beats in that bank page)."""
    return _bank_walk(requests, profile)[2]


def _bank_walk(requests: list[tuple[int, int]], profile: dict[str, Any]
               ) -> tuple[int, int, float]:
    page, banks, row_b = profile["bank_page_bytes"], profile["banks"], profile["row_bytes"]
    beat = profile["beat_bytes"]
    cyc, ro, db = profile.get("bank_cycle", 0), profile.get("row_open", 0.0), \
        profile.get("dram_beat", 0.0)
    local, prev = 0, None
    open_row: dict[int, int] = {}
    acts: dict[int, int] = {}
    busy: dict[int, float] = {}
    for addr, beats in requests:
        row = addr // row_b
        local += row == prev
        prev = row
        end = addr + beats * beat
        for a in range(addr - addr % page, end, page):
            b, r = (a // page) % banks, a // (page * banks)
            if open_row.get(b) != r:
                open_row[b] = r
                acts[b] = acts.get(b, 0) + 1
                n = (min(end, a + page) - max(addr, a)) // beat
                busy[b] = busy.get(b, 0.0) + max(cyc, ro + n * db if ro else 0.0)
    return local, max(acts.values(), default=0), max(busy.values(), default=0.0)


def price_port(requests: list[tuple[int, int]], profile: dict[str, Any],
               in_flight: int | None = None, local_requests: int = 0,
               bank_activations: int = 0, bank_busy: float | None = None) -> dict[str, Any]:
    """Cycles for one port's request list ``[(count, beats), ...]`` under a profile.
    ``local_requests`` and ``bank_activations`` (:func:`locality_counts`) are used only by
    a profile with a bank structure; ``bank_busy`` (:func:`bank_busy_cycles`), when given
    to a profile with ``row_open``, replaces ``bank_activations x bank_cycle`` as the bank
    bound."""
    beats = sum(c * b for c, b in requests)
    n_req = sum(c for c, _ in requests)
    if "request_cost" in profile:
        # Vitis adapter: calibrated per-request cost (at the calibration's in-flight depth),
        # scaled by the occupancy shortfall when fewer requests are kept ahead.
        calib = profile["in_flight_default"]
        depth = in_flight or calib
        scale = max(1.0, calib / max(depth, 1)) if depth < calib else 1.0
        cycles_req = sum(c * _interp_cost(profile["request_cost"], b) for c, b in requests) * scale
        port_bound = beats
        cycles = max(port_bound, cycles_req)
        binding = "request_cost" if cycles_req >= port_bound else "port"
        occ = None
    else:
        cap = profile["in_flight_cap"]
        depth = min(in_flight or profile["in_flight_default"], cap)
        max_burst = profile["max_burst_beats"]
        if any(b > max_burst for _, b in requests):
            raise ValueError(f"profile {profile.get('source', '')[:20]}: bursts exceed "
                             f"{max_burst} beats")
        port_bound = beats
        lat_sum = n_req * profile["latency_cycles"]
        lat_sum -= local_requests * profile.get("row_hit_saving", 0.0)
        occ = lat_sum / max(depth, 1)
        bank = (bank_busy if bank_busy is not None and "row_open" in profile
                else bank_activations * profile.get("bank_cycle", 0))
        cycles = max(port_bound, occ, bank)
        binding = ("bank" if bank >= max(port_bound, occ) else
                   "occupancy" if occ >= port_bound else "port")
    cycles *= 1.0 + profile["residual"]
    return {"beats": beats, "requests": n_req, "cycles": cycles, "binding": binding,
            "port_efficiency": beats / cycles if cycles else 0.0,
            "occupancy_bound_cycles": occ, "in_flight": depth}


@cost_model("hbm_pricing")
def hbm_pricing(phases: list[dict[str, Any]], profile: str = "axi3_hbm_pc_256",
                fixed_cycles: float = 0.0, clock_mhz: float | None = None) -> dict[str, Any]:
    """Price a request mix.

    ``phases``: ``[{"name": str, "ports": [{"name": str, "requests": [(count, beats), ...],
    "in_flight": int | None, "local_requests": int, "bank_activations": int,
    "bank_busy": float}, ...]}, ...]``; the last three keys are read only by a profile with
    a bank structure (:func:`locality_counts`, :func:`bank_busy_cycles`). Phases run back
    to back, a phase's ports in parallel (its time is its slowest port's).
    ``fixed_cycles`` adds non-overlapped kernel time.
    Returns per-phase/per-port cycles with the binding bound, totals in cycles and
    microseconds, delivered bytes and GB/s per port over the whole run, and the profile's
    provenance. Estimated, never measured (rule 5).
    """
    if profile not in PROFILES:
        raise KeyError(f"unknown profile {profile!r}; known: {sorted(PROFILES)}")
    prof = PROFILES[profile]
    mhz = clock_mhz or prof["clock_mhz"]
    out_phases = []
    total = 0.0
    port_bytes: dict[str, float] = {}
    for ph in phases:
        ports = []
        for p in ph["ports"]:
            r = price_port([tuple(x) for x in p["requests"]], prof, p.get("in_flight"),
                           int(p.get("local_requests", 0)), int(p.get("bank_activations", 0)),
                           p.get("bank_busy"))
            r["name"] = p.get("name", "port")
            port_bytes[r["name"]] = port_bytes.get(r["name"], 0.0) + r["beats"] * prof["beat_bytes"]
            ports.append(r)
        cyc = max((p["cycles"] for p in ports), default=0.0)
        out_phases.append({"name": ph.get("name", "phase"), "cycles": cyc, "ports": ports})
        total += cyc
    total += fixed_cycles
    seconds = total / (mhz * 1e6) if total else 0.0
    return {
        "profile": profile,
        "source": prof["source"],
        "clock_mhz": mhz,
        "phases": out_phases,
        "fixed_cycles": fixed_cycles,
        "cycles": total,
        "us": seconds * 1e6,
        "bytes_by_port": port_bytes,
        "gbps_by_port": {k: (v / seconds / 1e9 if seconds else 0.0) for k, v in port_bytes.items()},
        "port_ceiling_gbps": prof["beat_bytes"] * mhz * 1e6 / 1e9,
    }


def engine_runlength_mix(n_vectors: int, runlen: int, seed: int = 0) -> list[tuple[int, int]]:
    """The fetch engine's request mix for a uniform random {INT2, INT4, INT8, SKIP} tier map
    with same-tier runs of ``runlen`` vectors: three regions (1, 1, 2 beats per vector; a
    vector reads region A unless SKIP, B for INT4/INT8, C for INT8), consecutive needed
    vectors coalesced into bursts of at most 16 beats, split at 4 KiB pages. Pure Python
    (no numpy) so the estimator stays dependency-free."""
    import random

    rng = random.Random(seed)
    n_runs = -(-n_vectors // runlen)
    tiers = [t for t in (rng.choice((0, 1, 2, 3)) for _ in range(n_runs)) for _ in range(runlen)]
    tiers = tiers[:n_vectors]
    need = {0: lambda t: t != 3, 1: lambda t: t in (1, 2), 2: lambda t: t == 2}
    bpv = {0: 1, 1: 1, 2: 2}
    out: dict[int, int] = {}
    for region in (0, 1, 2):
        start = beats = None
        for v, t in enumerate(tiers):
            beat = v * bpv[region]
            if need[region](t):
                if (beats is not None and beats + bpv[region] <= 16
                        and (start % 128) + beats + bpv[region] <= 128):
                    beats += bpv[region]
                else:
                    if beats is not None:
                        out[beats] = out.get(beats, 0) + 1
                    start, beats = beat, bpv[region]
            elif beats is not None:
                out[beats] = out.get(beats, 0) + 1
                start = beats = None
        if beats is not None:
            out[beats] = out.get(beats, 0) + 1
    return sorted(out.items(), key=lambda kv: kv[0])
