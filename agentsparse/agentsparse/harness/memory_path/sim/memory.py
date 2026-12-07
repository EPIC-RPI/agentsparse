"""The full-wrapper simulation's memory with a stated tag-interleaving policy.

:class:`TaggedReadMemory` is :class:`agentsparse.hwtools.sim.AxiReadMemory` (same presets,
latency, banks and checks) whose choice of which AXI ID sends the next read beat follows a
:class:`~agentsparse.harness.memory_path.model.tag_policy.TagPolicy` instead of the
preset's own random pick. The harness drives ``ARID = req_tag``, so the policy acts on the
unit's tags directly. A point selects it with ``"rsp_policy"`` (a policy spec); without
one the run uses the plain preset and reproduces earlier records exactly.

Pure Python: importable (and tested) without a simulator.
"""

from __future__ import annotations

from typing import Any

from agentsparse.hwtools.sim import AxiReadMemory

from ..model.job import Job
from ..model.tag_policy import TagPolicy

MEMORY_ENV = "ASP_MP_MEMORY"  # memory preset by name (AxiReadMemory.PRESETS)
DEFAULT_MEMORY = "hbm_u280_banks2"  # default memory preset (harness.md)
BANK_PRESET = "hbm_u280_banks"  # the preset that models the DRAM's banks


def selected_preset() -> str:
    """The memory preset a simulation of this process (and its children) runs on:
    ``ASP_MP_MEMORY`` (``asp harness sim --memory`` sets it), else the default. Every
    harness that simulates on the HBM model (memory-path, stream, operator, the runtime's
    ``sim`` backend) takes it from here and records it in ``params.memory``."""
    import os

    return os.environ.get(MEMORY_ENV) or DEFAULT_MEMORY


class TaggedReadMemory(AxiReadMemory):
    """``AxiReadMemory`` with ``policy`` choosing the ID of every read beat (or burst)."""

    def __init__(self, mem: dict[int, bytes], *, policy: TagPolicy, **kw: Any) -> None:
        if policy.switch == "beat":
            kw["interleave_p"] = 1.0  # re-pick after every beat
        super().__init__(mem, **kw)
        self.policy = policy

    def begin_cycle(self) -> dict[str, Any]:
        at_cap = self.max_outstanding is not None and self.occupancy >= self.max_outstanding
        self._arready = (not at_cap) and self.rng.random() < self.ar_ready_p
        if self._cur_id is None:
            eligible = [i for i, q in self.queues.items()
                        if q and q[0]["ready_time"] <= self.cycle]
            if eligible and self.rng.random() < self.r_offer_p:
                self._cur_id = self.policy.pick(eligible, self.cycle)
        if self._cur_id is None:
            return {"arready": self._arready, "rvalid": False, "rdata": 0, "rid": 0,
                    "rlast": False}
        burst = self.queues[self._cur_id][0]
        return {"arready": self._arready, "rvalid": True,
                "rdata": int.from_bytes(self.mem[burst["beats"][burst["idx"]]], "little"),
                "rid": self._cur_id, "rlast": burst["idx"] == len(burst["beats"]) - 1}

    def stats(self) -> dict[str, Any]:
        out = super().stats()
        out["settings"]["rsp_policy"] = self.policy.to_dict()
        return out


def memory(preset: str, mem: dict[int, bytes], policy: Any = None, **overrides: Any
           ) -> AxiReadMemory:
    """The preset, with ``policy`` (a :class:`TagPolicy` spec) choosing the read IDs when
    given."""
    pol = TagPolicy.from_spec(policy, seed=int(overrides.get("seed", 0)))
    if pol is None:
        return AxiReadMemory.preset(preset, mem, **overrides)
    return TaggedReadMemory.preset(preset, mem, policy=pol, **overrides)


def bank_period(preset: str = BANK_PRESET) -> int:
    """Bytes after which the bank pattern repeats (banks x bank page): 16 KiB on the U280."""
    kw = AxiReadMemory.PRESETS[preset]
    return int(kw["banks"]) * int(kw["bank_page_bytes"])


def bank_warnings(job: Job, p: dict[str, Any], preset: str) -> list[str]:
    """One line when two of a job's concurrent streams (tags) start on the same DRAM bank:
    their start offsets differ by less than one bank page (1 KiB) modulo the bank period
    (16 KiB). On the card such streams open rows of the same bank in step and lose 1-14 %
    with maximum-length requests (2 to 8 streams; worse with small credits), and no memory
    preset reproduces it (README, *Several streams and banks*), so the warning is printed
    under every preset. One bank page of offset (1 KiB) removes the loss on the card."""
    if not job.tag_requests:
        return []
    period = bank_period()
    page = int(AxiReadMemory.PRESETS[BANK_PRESET]["bank_page_bytes"])
    starts = {t: r[0][0] for t, r in sorted(job.tag_requests.items()) if r}
    clash = [(a, b) for a in starts for b in starts
             if a < b and ((starts[b] - starts[a]) % period < page
                           or (starts[a] - starts[b]) % period < page)]
    if not clash:
        return []
    pairs = ", ".join(f"{a}/{b} ({abs(starts[b] - starts[a])} B apart)" for a, b in clash)
    return [f"streams {pairs} start on the same bank (offsets within {page} B modulo the "
            f"{period // 1024} KiB bank period): on the card they collide and lose 1-14 % "
            f"(more at small credits), which {preset} does not model; offset each region "
            f"by a bank page ({page} B, or a 4 KiB page)"]
