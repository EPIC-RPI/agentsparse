"""Job builder for the multi-stream bank sweep (``points_banks_card.json``): several
sequential regions read through ``mp_index_gather`` in a stated order, on one AXI ID.

``mp_zip2`` reads K regions on K tags, and the order across tags is its timing (credits,
turn taking). This builder states the same address pattern as an explicit index list for
the single-tag index gather, so the card can be asked the identifying question: is the
multi-stream loss a property of the address sequence alone (it appears on one ID too), or
of several IDs (the memory reorders across them)? It also reaches what ``mp_zip2`` cannot:
request lengths below 16 beats, K = 3 or 8 regions, offsets below a page, and a stated
turn-taking granularity.

Point knobs (all integers): ``regions`` K (default 4); ``spacing`` bytes between two
regions' starts (default 1 MiB; a multiple of the block); ``block_beats`` L (1, 2, 4, 8
or 16; default 16); ``group`` G, requests a region issues before the next region's turn
(default 1 = strict turns); ``n`` requests in all (default 4096, the side table's size);
``seed`` (data). Region ``s`` reads blocks ``s * spacing / (L * 32) + j``, j = 0, 1, ...,
in order; the turns go 0, 1, ..., K-1, 0, ... . Requests are never coalesced. Regions may
overlap (a spacing below a region's length): they are reads, so the image just covers the
span.

    {"unit": "mp_index_gather", "job_ref":
     "agentsparse.harness.memory_path.example.bank_jobs::job",
     "point": {"regions": 4, "spacing": 1048576, "block_beats": 16}, "mode": "sink"}
"""

from __future__ import annotations

from typing import Any

from ..model import index_gather
from ..model.job import Job

PATTERN = "interleave"  # the ``pattern`` knob its records carry


def indices(regions: int, spacing: int, block_beats: int, group: int, n: int,
            beat_bytes: int = 32) -> list[int]:
    """Block indices in issue order (see the module docstring)."""
    step = block_beats * beat_bytes
    if regions < 1 or group < 1 or n < 1:
        raise ValueError("regions, group and n must be positive")
    if spacing % step:
        raise ValueError(f"spacing {spacing} B is not a multiple of the {step} B block")
    first = [s * spacing // step for s in range(regions)]
    taken = [0] * regions
    out: list[int] = []
    while len(out) < n:
        for s in range(regions):
            for _ in range(group):
                if len(out) == n:
                    return out
                out.append(first[s] + taken[s])
                taken[s] += 1
    return out


def job(point: dict[str, Any], p: dict[str, Any]) -> Job:
    """The index-gather job for one point (knobs in the module docstring)."""
    k = int(point.get("regions", 4))
    spacing = int(point.get("spacing", 1 << 20))
    block = int(point.get("block_beats", 16))
    group = int(point.get("group", 1))
    n = int(point.get("n", 4096))
    seed = int(point.get("seed", 0))
    idx = indices(k, spacing, block, group, n, p["BEAT_BYTES"])
    out = index_gather.job({"indices": idx, "block_beats": block, "coalesce": False,
                            "seed": seed}, p)
    out.point = {"pattern": PATTERN, "regions": k, "spacing": spacing, "block_beats": block,
                 "group": group, "n": n, "coalesce": False, "seed": seed}
    return out
