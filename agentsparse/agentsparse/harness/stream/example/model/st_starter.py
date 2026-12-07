"""Golden model of hw/rtl/st_starter.sv and its stream-harness job (agentsparse harness
stream). Started as a copy of the baseline: replace ``run`` with the unit's behaviour first,
then the RTL."""

from typing import Any

from agentsparse.harness.stream.model import passthrough
from agentsparse.harness.stream.model.job import StreamJob, input_frame


def run(words: list[int], p: dict[str, Any], cfg_user: int = 0) -> list[int]:
    """The output frame (OUT_W-bit words) for one input frame (IN_W-bit words)."""
    return passthrough.run(words, p)


def job(point: dict[str, Any], p: dict[str, Any]) -> StreamJob:
    """The harness job at one point: knobs ``n`` (default 4096) and ``seed``, or a
    ``capture`` replayed through bridge."""
    frame, workload = input_frame(point, p)
    knobs = {k: v for k, v in point.items() if k in ("n", "seed", "capture", "limit")}
    return StreamJob(unit="st_starter", words=frame, cfg_user=0, expected=run(frame, p),
                     point=knobs or {"n": len(frame)}, workload=workload)
