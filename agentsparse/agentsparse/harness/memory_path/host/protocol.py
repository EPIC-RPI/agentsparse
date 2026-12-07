"""The job protocol shared by the simulation environment and the card host: which register
values a job writes, where its data and output live, and how a finished job is judged.

Both tiers call :func:`job_registers` and :func:`judge`, so a unit is configured and checked
the same way in cocotb and on the U280 and their numbers are comparable point for point.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

from ..model import config, csr
from ..model.checksum import basis
from ..model.job import Job, check, derived, expected_counters

PAGE = 4096
# Fixed device-side layout of one job inside its buffer (sim uses the same offsets from a
# base with high address bits set, so 64-bit address paths are exercised).
SIM_BASE = 0x1_0000_0000
SIM_OUT_GAP = 0x8000_0000  # output region at base + this (bit 31 of the low word set)
SCRATCH_TEST = 0x80000001  # written and read back before every job (bit 31 set on purpose)
DEFAULT_THROTTLE = 0xAAAAAAAA  # throttled mode: ready every other cycle


def align(n: int, a: int = PAGE) -> int:
    return (n + a - 1) // a * a


def load_job_fn(ref: str):
    """``"package.module::func"`` or ``"/path/file.py::func"`` -> the callable."""
    target, _, func = ref.partition("::")
    func = func or "job"
    if target.endswith(".py"):
        spec = importlib.util.spec_from_file_location(Path(target).stem, target)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {target}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, func)


BUILTIN_JOBS = {
    "mp_passthrough": "agentsparse.harness.memory_path.model.passthrough::job",
    "mp_index_gather": "agentsparse.harness.memory_path.model.index_gather::job",
    "mp_zip2": "agentsparse.harness.memory_path.model.zip2::job",
    "mp_dup": "agentsparse.harness.memory_path.model.dup::job",
}


def build_job(unit: str, point: dict[str, Any], p: dict[str, Any], job_ref: str | None = None
              ) -> Job:
    fn = load_job_fn(job_ref or BUILTIN_JOBS[unit])
    job = fn(point, p)
    check(job, p)
    return job


def baseline_job(job: Job, p: dict[str, Any], seed: int = 0, ref: str | None = None
                 ) -> Job:
    """The baseline at a unit's point. By default a pass-through of the same output volume
    (``out_beats x OUT_BEATS`` read beats). With ``ref`` (a study's ``[harness]
    baseline_job``, ``"/abs/model/file.py::function"``), ``function(job, p)`` states it: the
    pass-through job that stands for what the consumer would have had to read without the
    unit (harness README, *Custom baselines*). Either way the result carries the unit's
    point, so its records pair with the unit's."""
    from ..model import passthrough

    if ref:
        base = load_job_fn(ref)(job, p)
        if not isinstance(base, Job) or base.unit != "mp_passthrough":
            raise ValueError(f"baseline_job {ref} must return a Job of mp_passthrough (the "
                             f"kernel's unit 0), got {getattr(base, 'unit', type(base))!r}")
        check(base, p)
    else:
        base = passthrough.job({"beats": job.out_beats(p) * p["OUT_BEATS"], "seed": seed}, p)
    base.point = dict(job.point)
    return base


def job_registers(job: Job, unit_index: int, mode: str, base: int, out_base: int,
                  throttle: int = DEFAULT_THROTTLE) -> dict[int, int]:
    """Register writes (offset -> 32-bit value, in this order) that configure one job."""
    if base % PAGE or out_base % PAGE:
        raise ValueError("cfg_base and out_base must be page aligned")
    return {
        csr.MODE: config.CONSUMER_MODES[mode],
        csr.UNIT_SEL: unit_index,
        csr.BASE: base & 0xFFFFFFFF,
        csr.BASE + 4: base >> 32,
        csr.OUT_BASE: out_base & 0xFFFFFFFF,
        csr.OUT_BASE + 4: out_base >> 32,
        csr.LEN: job.cfg_len,
        csr.USER: job.cfg_user,
        csr.THROTTLE: throttle & 0xFFFFFFFF,
    }


def judge(job: Job, raw: dict[str, Any], p: dict[str, Any], mode: str,
          drained: bytes | None, clk_mhz: float | None = None) -> dict[str, Any]:
    """Bit-exactness and the contract's coefficients for a finished job.

    ``raw`` holds ``counters``, ``checksum`` and ``scratch`` as read back; ``drained`` is the
    output region (drain mode) or ``None``. Every check that fails is listed in
    ``mismatches``; ``bit_exact`` is true only when the output (drain) or its checksum
    (sink, throttled) matches the golden model and the deterministic counters agree.
    ``bit_exact_basis`` says which (``model/checksum.py::basis``): in sink and throttled
    mode it is checksum-equal, not output-equal, unless the caller compared the stream
    (the simulation does and says so)."""
    exp = expected_counters(job, p)
    bad = []
    if raw["checksum"] != exp["checksum"]:
        bad.append(f"checksum {raw['checksum']:#018x} != golden {exp['checksum']:#018x}")
    for key in ("out_beats", "requests", "beats_requested", "beats_delivered"):
        if key in exp and raw["counters"][key] != exp[key]:
            bad.append(f"{key} {raw['counters'][key]} != golden {exp[key]}")
    if raw.get("scratch") != SCRATCH_TEST:
        bad.append(f"SCRATCH read back {raw.get('scratch')} != {SCRATCH_TEST:#x} (host path)")
    if mode == "drain" and drained != job.expected:
        first = next((i for i, (a, b) in enumerate(zip(drained or b"", job.expected,
                                                      strict=False)) if a != b), None)
        bad.append(f"drained output differs from golden (first byte {first})")
    out = {
        "unit": job.unit,
        "mode": mode,
        "point": job.point,
        "bit_exact": not bad,
        # what bit_exact means here (a sink/throttled job: checksum-equal only)
        "bit_exact_basis": basis(mode),
        "mismatches": bad,
        "counters": raw["counters"],
        "checksum": raw["checksum"],
        **derived(raw["counters"], p, clk_mhz),
    }
    return out


def harness_params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    return config.params(overrides)
