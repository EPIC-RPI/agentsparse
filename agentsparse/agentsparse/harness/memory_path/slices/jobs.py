"""Job builder for precision-sliced paged reads: the read pattern of a unit that stores each
page of a paged cache as four slices of equal size and reads 1 to 4 of them, most
significant first, depending on the precision the page is given.

One page holds ``4 x G`` bytes: slice ``s`` (0 = most significant) is ``G`` bytes, the
granule. A page read at 8 / 6 / 4 / 2 bits reads slices ``0..3`` / ``0..2`` / ``0..1`` /
``0``. The traffic is stated as an explicit index list for the single-ID
``mp_index_gather`` with blocks of ``min(G, 512 B)`` (16 beats at most), coalesced: from
``G = 512 B`` up every request is one maximum-length burst and a slice is ``G / 512``
consecutive requests; below it (128 and 256 B, the controls under one burst) the gather
joins slices that are adjacent in memory (a ``contig`` page) into one request, as a unit
reading a byte range would. The harness's pass-through unit stands for the consumer; no
new unit or bitstream is needed.

**Layouts** (byte offsets inside one stream's area; ``N`` pages in the pool):

- ``contig``: a page's slices back to back, page ``p`` at ``p x 4G``; a page read at ``k``
  slices is one contiguous ``k x G`` range.
- ``regions``: four slice regions, slice ``s`` of page ``p`` at ``s x R + p x G`` with
  ``R = N x G`` (a multiple of the 16 KiB bank period): a page's slices sit on the same
  bank in four different rows.
- ``regions_skew``: the same with region ``s`` moved by ``s x 4 KiB`` (the harness's
  placement rule): a page's slices sit on four different banks.
- ``rowtile``: slices of a page in one 16 KiB block (one row in every bank) on different
  banks: block ``b`` holds pages ``b m .. b m + m - 1`` with ``m = 16 KiB / 4G``; slice
  ``s`` of the ``j``-th page of the block is at ``b x 16 KiB + s x 4 KiB + j x G``. Inside
  one pseudo-channel this is the nearest analogue of tiling slices across the two
  pseudo-channels of a row; for ``G = 4 KiB`` it is ``contig``.
- ``contig_pad``: ``contig`` with one bank page (1 KiB) between pages, page ``p`` at
  ``p x (4G + 1 KiB)``, so consecutive pages start on different banks. Added after the
  first card sweep: there ``contig`` pages of 16 KiB (``G = 4 KiB``) all start on bank 0,
  and 4 or 8 streams reading them lost 6-15 % that no memory preset shows.

**Queries.** A stream reads queries one after the other. A query selects ``pages``
distinct pages of its stream's pool in seeded random order (the order a selection hands
them over in, ranked), gives the first pages the highest precision according to ``mix``
(fractions of pages at 8, 6, 4 and 2 bits, rounded by largest remainder) and reads each
page's slices in slice order. ``streams`` streams have pools in disjoint areas and take
turns (``turn``: ``request``, ``slice`` or ``page`` per turn), all on the one AXI ID: the
harness's bank sweep showed the collision of concurrent streams is a property of the
address sequence, not of the IDs (README, *Several streams and banks*).

**Length.** ``queries`` = 0 (default) runs queries until the job holds ``n`` blocks in
all (default 1024, = requests from 512 B up; the job is then cut at ``n``: a steady-state
measurement of the pattern); ``queries`` = q >= 1 runs exactly q queries per stream (a
whole-query measurement, ramp included). At most 4096 blocks (the side table).

Point knobs: ``layout``, ``granule`` (bytes: 128, 256, or a multiple of 512 up to
4096), ``pages``, ``mix``
(a name in :data:`MIXES` or four fractions), ``streams``, ``turn``, ``queries``, ``n``,
``pool`` (pages per stream, default 256), ``seed``.

    {"unit": "mp_index_gather", "job_ref":
     "agentsparse.harness.memory_path.slices.jobs::job",
     "point": {"layout": "regions", "granule": 1024, "pages": 32, "mix": "even"}}
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from ..model import index_gather
from ..model.job import Job

BEAT_BYTES = 32  # 256-bit beats (the calibrated configuration)
BURST = 512  # bytes of one maximum-length (16-beat) request
SLICES = 4  # slices per page; precision 2 x (slices read) bits
BITS = (8, 6, 4, 2)  # precision tiers, highest first; tier t reads SLICES - t slices
ROW_BLOCK = 16 * 1024  # the bank period: one row in each of 16 banks of 1 KiB pages
REGION_SKEW = 4 * 1024  # regions_skew moves region s by s x this
SWEEP_LAYOUTS = ("contig", "regions", "regions_skew", "rowtile")  # the first card sweep's
LAYOUTS = (*SWEEP_LAYOUTS, "contig_pad")
PAGE_PAD = 1024  # contig_pad: bytes between pages (one bank page)
TURNS = ("request", "slice", "page")
GRANULES = (512, 1024, 2048, 4096)  # the sweep's; 128 and 256 B are sub-burst controls
MIXES: dict[str, tuple[float, float, float, float]] = {
    "8bit": (1.0, 0.0, 0.0, 0.0),  # every page at full precision
    "even": (0.25, 0.25, 0.25, 0.25),
    "high": (0.5, 0.3, 0.1, 0.1),  # skewed to high precision
    "low": (0.1, 0.1, 0.3, 0.5),  # skewed to low precision
    "2bit": (0.0, 0.0, 0.0, 1.0),  # one slice of every page
}
MAX_REQUESTS = 4096  # the side table's words
DEFAULT_N = 1024
DEFAULT_POOL = 256


@dataclass(frozen=True)
class Shape:
    layout: str
    granule: int
    pool: int

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout {self.layout!r}: one of {LAYOUTS}")
        g = self.granule
        if (g < BURST and (g < BEAT_BYTES or g & (g - 1))) or (g >= BURST and g % BURST) \
                or g > ROW_BLOCK // SLICES:
            raise ValueError(f"granule {g} B: a power of two from {BEAT_BYTES} B below "
                             f"{BURST} B, else a multiple of {BURST} B, at most "
                             f"{ROW_BLOCK // SLICES} B")
        if self.pool < 1:
            raise ValueError("pool must be positive")

    @property
    def block(self) -> int:
        """Bytes of one gather block (one request unless coalesced)."""
        return min(self.granule, BURST)

    @property
    def region(self) -> int:
        """Bytes of one slice region (``regions`` layouts), whole bank periods."""
        return -(-self.pool * self.granule // ROW_BLOCK) * ROW_BLOCK

    @property
    def per_block(self) -> int:
        """Pages per 16 KiB block (``rowtile``)."""
        return ROW_BLOCK // (SLICES * self.granule)

    def area(self) -> int:
        """Bytes one stream's pool spans (a multiple of the bank period)."""
        if self.layout in ("contig", "rowtile"):
            span = self.pool * SLICES * self.granule
        elif self.layout == "contig_pad":
            span = self.pool * (SLICES * self.granule + PAGE_PAD)
        else:
            span = SLICES * self.region + (SLICES - 1) * (
                REGION_SKEW if self.layout == "regions_skew" else 0)
        return -(-span // ROW_BLOCK) * ROW_BLOCK

    def slice_offset(self, page: int, s: int) -> int:
        """Byte offset of slice ``s`` of ``page`` inside the stream's area."""
        g = self.granule
        if self.layout == "contig":
            return page * SLICES * g + s * g
        if self.layout == "contig_pad":
            return page * (SLICES * g + PAGE_PAD) + s * g
        if self.layout == "regions":
            return s * self.region + page * g
        if self.layout == "regions_skew":
            return s * (self.region + REGION_SKEW) + page * g
        b, j = divmod(page, self.per_block)
        return b * ROW_BLOCK + s * (ROW_BLOCK // SLICES) + j * g


def mix_of(spec: Any) -> tuple[float, float, float, float]:
    if isinstance(spec, str):
        if spec not in MIXES:
            raise ValueError(f"mix {spec!r}: one of {sorted(MIXES)} or four fractions")
        return MIXES[spec]
    vals = tuple(float(v) for v in spec)
    if len(vals) != len(BITS) or any(v < 0 for v in vals) or abs(sum(vals) - 1) > 1e-9:
        raise ValueError(f"mix {spec!r}: four non-negative fractions summing to 1")
    return vals  # type: ignore[return-value]


def tier_counts(pages: int, mix: tuple[float, ...]) -> list[int]:
    """Pages at 8, 6, 4, 2 bits (largest remainder, ties to the higher precision)."""
    raw = [pages * f for f in mix]
    out = [int(r) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - out[i]), i))
    for i in order[:pages - sum(out)]:
        out[i] += 1
    return out


def slices_per_page(pages: int, mix: tuple[float, ...]) -> list[int]:
    """Slices read per page, in rank order (highest precision first)."""
    out: list[int] = []
    for t, c in enumerate(tier_counts(pages, mix)):
        out += [SLICES - t] * c
    return out


def query_bytes(pages: int, mix: Any, granule: int) -> int:
    """Bytes one query reads."""
    return sum(slices_per_page(pages, mix_of(mix))) * granule


def query_reads(shape: Shape, pages: int, mix: tuple[float, ...], rng: random.Random
                ) -> list[list[list[int]]]:
    """One query: per page (rank order), per slice read, its block offsets."""
    if pages > shape.pool:
        raise ValueError(f"pages {pages} exceeds the pool of {shape.pool}")
    chosen = rng.sample(range(shape.pool), pages)
    step = shape.block
    out = []
    for page, k in zip(chosen, slices_per_page(pages, mix), strict=True):
        out.append([[shape.slice_offset(page, s) + r * step
                     for r in range(shape.granule // step)] for s in range(k)])
    return out


def _units(query: list[list[list[int]]], turn: str) -> list[list[int]]:
    """A query's requests grouped into the units a stream issues per turn."""
    if turn == "page":
        return [[o for sl in page for o in sl] for page in query]
    if turn == "slice":
        return [sl for page in query for sl in page]
    return [[o] for page in query for sl in page for o in sl]


@dataclass
class Plan:
    offsets: list[int]  # block byte offsets in issue order
    block: int  # bytes per block
    queries: int  # queries started over all streams
    query_blocks: int  # blocks of one query
    knobs: dict[str, Any]


def plan(point: dict[str, Any]) -> Plan:
    """The request sequence of one point (knobs in the module docstring)."""
    shape = Shape(str(point.get("layout", "contig")), int(point.get("granule", 1024)),
                  int(point.get("pool", DEFAULT_POOL)))
    pages = int(point.get("pages", 32))
    mix_spec = point.get("mix", "even")
    mix = mix_of(mix_spec)
    streams = int(point.get("streams", 1))
    turn = str(point.get("turn", "request"))
    queries = int(point.get("queries", 0))
    n = int(point.get("n", DEFAULT_N))
    seed = int(point.get("seed", 0))
    if turn not in TURNS:
        raise ValueError(f"turn {turn!r}: one of {TURNS}")
    if streams < 1 or pages < 1 or queries < 0 or n < 1:
        raise ValueError("streams, pages and n must be positive, queries >= 0")
    per_query = sum(slices_per_page(pages, mix)) * shape.granule // shape.block
    want = per_query * queries * streams if queries else n
    if want > MAX_REQUESTS:
        raise ValueError(f"{want} blocks exceed the side table ({MAX_REQUESTS}): lower "
                         "pages, queries, streams or n")
    area = shape.area()
    per_stream: list[list[list[int]]] = []
    started = 0
    for t in range(streams):
        rng = random.Random(seed * 1009 + t)
        units: list[list[int]] = []
        got, q = 0, 0
        while (q < queries) if queries else (got < -(-n // streams)):
            for u in _units(query_reads(shape, pages, mix, rng), turn):
                units.append([t * area + o for o in u])
                got += len(u)
            q += 1
        started += q
        per_stream.append(units)
    offsets: list[int] = []
    depth = max(len(u) for u in per_stream)
    for i in range(depth):
        for units in per_stream:
            if i < len(units):
                offsets += units[i]
    if not queries:
        offsets = offsets[:n]
    knobs = {"layout": shape.layout, "granule": shape.granule, "pages": pages,
             "mix": mix_spec if isinstance(mix_spec, str) else "/".join(map(str, mix)),
             "streams": streams, "turn": turn, "queries": queries,
             "n": len(offsets), "pool": shape.pool, "seed": seed}
    return Plan(offsets, shape.block, started, per_query, knobs)


def job(point: dict[str, Any], p: dict[str, Any]) -> Job:
    """The index-gather job for one point (knobs in the module docstring)."""
    if p["BEAT_BYTES"] != BEAT_BYTES or p["MAX_BURST"] * BEAT_BYTES < BURST:
        raise ValueError("slice jobs assume 256-bit beats and bursts of 16 beats or more")
    pl = plan(point)
    idx = [o // pl.block for o in pl.offsets]
    out = index_gather.job({"indices": idx, "block_beats": pl.block // BEAT_BYTES,
                            "coalesce": True, "seed": pl.knobs["seed"]}, p)
    out.point = {"pattern": "slices", **pl.knobs}
    return out


def bank_of(offset: int) -> int:
    """The DRAM bank of a byte offset under the harness's measured map (1 KiB bank pages,
    16 banks: ``hwtools.sim.U280_BANK_MAP``): for reading the patterns, not for the models."""
    from agentsparse.hwtools.sim import U280_BANK_MAP

    return (offset // U280_BANK_MAP["bank_page_bytes"]) % U280_BANK_MAP["banks"]
