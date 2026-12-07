"""The job protocol of the stream harness, shared by its simulation and by the memory-path
kernel that carries a stream unit to the card: which job a points-file entry means, its
baseline, how a finished run is judged, and the memory-path job of a stream unit in its
kernel slot (:func:`slot_job`, a ``job_ref`` the memory-path simulation and card host
accept as they are).
"""

from __future__ import annotations

import json
import os
from typing import Any

from agentsparse.harness.memory_path.host.protocol import load_job_fn
from agentsparse.harness.memory_path.model.job import Job

from ..model import config, feed, passthrough
from ..model.checksum import fletcher
from ..model.job import StreamJob, check, derived, expected_counters
from ..model.words import to_bytes

BUILTIN_JOBS = {
    "st_passthrough": "agentsparse.harness.stream.model.passthrough::job",
    "st_rle": "agentsparse.harness.stream.model.rle::job",
}
ENV_PARAMS = "ASP_ST_PARAMS"  # stream-harness overrides of a kernel run (JSON)


def build_job(unit: str, point: dict[str, Any], p: dict[str, Any],
              job_ref: str | None = None) -> StreamJob:
    if not job_ref and unit not in BUILTIN_JOBS:
        raise ValueError(f"unit {unit}: no job builder (a study unit names "
                         "model/<unit>.py::job; asp harness sim finds it)")
    job = load_job_fn(job_ref or BUILTIN_JOBS[unit])(point, p)
    check(job, p)
    return job


def baseline_job(job: StreamJob, p: dict[str, Any]) -> StreamJob:
    """The baseline at a unit's point: the same input frame through ``st_passthrough``
    (what the consumer would receive without the unit), carrying the unit's point so its
    records pair with the unit's."""
    return StreamJob(unit="st_passthrough", words=list(job.words), cfg_user=0,
                     expected=passthrough.run(job.words, p), point=dict(job.point),
                     workload=job.workload)


def run_job(run: dict[str, Any], p: dict[str, Any]) -> StreamJob:
    """The job of one simulated run (``sim/run.py`` expands points into runs)."""
    job = build_job(run["unit"], run.get("point", {}), p, run.get("job_ref"))
    return baseline_job(job, p) if run.get("as_baseline") else job


def judge(job: StreamJob, raw: dict[str, Any], p: dict[str, Any], *,
          out: list[int] | None = None, lasts: list[int] | None = None,
          clk_mhz: float | None = None) -> dict[str, Any]:
    """Bit-exactness and the coefficients of a finished run. ``raw`` holds the wrapper's
    ``counters`` and ``checksum``; ``out`` / ``lasts`` (simulation) the words the consumer
    took and the positions of ``out_last``. Every failed check is listed in
    ``mismatches``."""
    bad = []
    if raw["checksum"] != job.checksum(p):
        bad.append(f"checksum {raw['checksum']:#018x} != golden {job.checksum(p):#018x}")
    for key, want in expected_counters(job).items():
        if raw["counters"][key] != want:
            bad.append(f"{key} {raw['counters'][key]} != golden {want}")
    if out is not None and out != job.expected:
        first = next((i for i, (a, b) in enumerate(zip(out, job.expected, strict=False))
                      if a != b), min(len(out), len(job.expected)))
        bad.append(f"output differs from golden at word {first} ({len(out)} words, "
                   f"golden {len(job.expected)})")
    if lasts is not None and lasts != [len(job.expected) - 1]:
        bad.append(f"out_last at words {lasts[:4]}, golden [{len(job.expected) - 1}]")
    return {"unit": job.unit, "point": job.point, "workload": job.workload,
            "bit_exact": not bad, "mismatches": bad, "counters": raw["counters"],
            "checksum": raw["checksum"], **derived(raw["counters"], p, clk_mhz)}


# ── the memory-path kernel slot ─────────────────────────────────────────────────────────


def stream_params() -> dict[str, Any]:
    """The stream parameters of a kernel run: the defaults and ``ASP_ST_PARAMS``."""
    return config.params(json.loads(os.environ.get(ENV_PARAMS) or "{}"))


BUILTIN_RUNS = {u: ref.replace("::job", "::run") for u, ref in BUILTIN_JOBS.items()}


def _slot(point: dict[str, Any], p: dict[str, Any]) -> tuple[Job, dict[str, int]]:
    """(memory-path job, the unit-side expectations) of one kernel point (:func:`slot_job`)."""
    st = stream_params()
    feed.check_widths(p, st)
    unit = point["st_unit"]
    knobs = {k: v for k, v in point.items() if not k.startswith("st_")
             and k not in ("frames", "source_pattern")}
    job = build_job(unit, knobs, st, point.get("st_job_ref"))
    run_ref = (point.get("st_job_ref") or BUILTIN_JOBS[unit]).rsplit("::", 1)[0] + "::run"
    if point.get("st_as_baseline"):
        job = baseline_job(job, st)
        unit, run_ref = job.unit, BUILTIN_RUNS["st_passthrough"]
    image = b"".join(to_bytes(job.words, st["IN_W"]))
    if len(image) % p["BEAT_BYTES"]:
        raise ValueError(f"{unit}: a kernel frame is whole {p['BEAT_W']}-bit beats; "
                         f"{len(job.words)} words of {st['IN_W']} bits are not")
    beats = len(image) // p["BEAT_BYTES"]
    frames = int(point.get("frames", 1))
    if frames < 1 or beats % frames:
        raise ValueError(f"{unit}: {beats} beats do not split into {frames} equal frames")
    frame_beats = beats // frames if frames > 1 else 0
    if frames > 1:
        run = load_job_fn(run_ref)
        outs = [run(f, st, job.cfg_user) for f in
                feed.unit_frames(image, beats, p, st, frame_beats)]
    else:
        outs = [job.expected]
    requests, unit_in, expected = feed.run(image, beats, outs, p, st, 0, frame_beats)
    seen = unit_in if frames > 1 else [unit_in]
    if [w for f in seen for w in f] != job.words:
        raise ValueError(f"{unit}: the feed would not deliver the job's frame as built")
    from .. import kernel

    words_out = [w for f in outs for w in f]
    mjob = Job(unit=kernel.slot_name(unit), image=image, cfg_len=beats,
               cfg_user=job.cfg_user, expected=expected, requests=requests,
               table=[frame_beats, int(point.get("source_pattern", 0)) & 0xFFFFFFFF],
               point=dict(point))
    expect = {"in_beats": len(job.words), "out_beats": len(words_out),
              "checksum": fletcher(words_out, st["OUT_W"]), "frames": frames}
    return mjob, expect


def slot_job(point: dict[str, Any], p: dict[str, Any]) -> Job:
    """The memory-path job of the stream unit ``point["st_unit"]`` in its kernel slot
    (``kernel.slot_name``): the unit's frame as whole read beats at ``cfg_base``, the
    golden output re-cut into read beats (``model/feed.py``), and the side table
    ``[frame_beats, source_pattern]``. Kernel knobs: ``frames`` (equal input frames per
    job, the unit's golden ``run`` applied to each), ``source_pattern`` (the source's offer
    pattern, bit k%32 = may a new beat be offered in cycle k; 0 = full rate),
    ``st_job_ref`` (a study's job builder; its module's ``run`` for frames),
    ``st_as_baseline`` (the same input through ``st_passthrough``). The other knobs are
    the unit's own."""
    return _slot(point, p)[0]


def slot_expect(point: dict[str, Any], p: dict[str, Any]) -> dict[str, int]:
    """What the slot's unit-side counters and checksum must read after the job."""
    return _slot(point, p)[1]


def judge_stream(raw: dict[str, Any], expect: dict[str, int], st: dict[str, Any],
                 clk_mhz: float | None = None) -> dict[str, Any]:
    """The unit-side check of a kernel job (the status window): beats in and out and the
    checksum of the unit's output words, plus the stream coefficients."""
    bad = []
    for key in ("in_beats", "out_beats"):
        if raw["counters"][key] != expect[key]:
            bad.append(f"unit-side {key} {raw['counters'][key]} != golden {expect[key]}")
    if raw["checksum"] != expect["checksum"]:
        bad.append(f"unit-side checksum {raw['checksum']:#018x} != golden "
                   f"{expect['checksum']:#018x}")
    return {"stream_ok": not bad, "stream_mismatches": bad, "stream_counters": raw["counters"],
            "stream_checksum": raw["checksum"], "frames": expect["frames"],
            **{f"st_{k}": v for k, v in derived(raw["counters"], st, clk_mhz).items()}}
