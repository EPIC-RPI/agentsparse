"""How the responses of several tags share one response stream: the seeded policy the
harness's test environments use to interleave streams (harness.md: responses of one tag
return in request order; tags may interleave).

A memory with several tags outstanding keeps one in-order queue per tag. Whenever the
response stream is free, the policy picks which tag whose head is ready sends the next
beat; with ``switch = "beat"`` it may pick again after every beat (AXI read interleaving
across IDs), with ``"burst"`` only after a request's last beat. Policies:

- ``random``: a seeded uniform choice among the ready tags (the default);
- ``round_robin``: the next ready tag after the last one served;
- ``starve``: random, except that tag ``starve_tag`` is never served during the first
  ``starve_cycles`` cycles of every ``starve_period`` (default ``4 * starve_cycles``;
  ``0`` = once, from cycle 0), so one stream falls behind the others by up to that many
  cycles and a unit's buffers must absorb the skew.

Used by ``tb/common.py::UnitEnv`` (unit testbenches) and by the full-wrapper simulation's
memory (``sim/memory.py::TaggedReadMemory``, a point's ``"rsp_policy"``), the same object
in both, so a unit sees the same kind of skew alone and in the kernel.

    TagPolicy.from_spec("round_robin")
    TagPolicy.from_spec({"kind": "starve", "starve_tag": 1, "starve_cycles": 400})
    TagPolicy.from_spec("starve:1:400")      # kind:tag:cycles[:period]
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any

KINDS = ("random", "round_robin", "starve")
SWITCHES = ("beat", "burst")


@dataclass
class TagPolicy:
    kind: str = "random"
    seed: int = 0
    switch: str = "beat"
    starve_tag: int = 1
    starve_cycles: int = 256
    starve_period: int | None = None
    _rng: random.Random = field(init=False, repr=False, compare=False)
    _last: int = field(init=False, default=-1, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown tag policy {self.kind!r}; one of {KINDS}")
        if self.switch not in SWITCHES:
            raise ValueError(f"switch must be one of {SWITCHES}")
        if self.starve_cycles < 0 or (self.starve_period or 0) < 0:
            raise ValueError("starve_cycles and starve_period must be >= 0")
        self._rng = random.Random(self.seed)

    @classmethod
    def from_spec(cls, spec: str | dict[str, Any] | TagPolicy | None, seed: int = 0
                  ) -> TagPolicy | None:
        """A policy from a name, ``"starve:TAG:CYCLES[:PERIOD]"``, a dict of the fields or
        a policy; ``None`` stays ``None``. ``seed`` applies when the spec names none."""
        if spec is None or isinstance(spec, TagPolicy):
            return spec
        if isinstance(spec, str):
            kind, *rest = spec.split(":")
            kw: dict[str, Any] = {"kind": kind, "seed": seed}
            for key, val in zip(("starve_tag", "starve_cycles", "starve_period"), rest,
                                strict=False):
                kw[key] = int(val)
            return cls(**kw)
        return cls(**{"seed": seed, **spec})

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}

    def period(self) -> int:
        return 4 * self.starve_cycles if self.starve_period is None else self.starve_period

    def blocked(self, tag: int, cycle: int) -> bool:
        """``tag`` may not send a beat in ``cycle``."""
        if self.kind != "starve" or tag != self.starve_tag:
            return False
        period = self.period()
        phase = cycle % period if period else cycle
        return phase < self.starve_cycles

    def pick(self, ready: list[int], cycle: int) -> int | None:
        """The tag that sends the next beat, among the tags whose head is ready."""
        cands = sorted(t for t in ready if not self.blocked(t, cycle))
        if not cands:
            return None
        if self.kind == "round_robin":
            after = [t for t in cands if t > self._last]
            tag = after[0] if after else cands[0]
        else:
            tag = self._rng.choice(cands)
        self._last = tag
        return tag


def interleave(queues: dict[int, list[Any]], ready_at: dict[int, list[int]],
               policy: TagPolicy) -> list[tuple[int, int, Any]]:
    """Reference schedule of an always-ready receiver: ``(cycle, tag, beat)`` in delivery
    order, with ``queues[tag]`` the tag's beats in order and ``ready_at[tag]`` the cycle
    each becomes ready. Shows the policy's order; the environments run it cycle by cycle."""
    pos = dict.fromkeys(queues, 0)
    out: list[tuple[int, int, Any]] = []
    cycle = 0
    total = sum(len(q) for q in queues.values())
    while len(out) < total:
        ready = [t for t, q in queues.items() if pos[t] < len(q) and ready_at[t][pos[t]] <= cycle]
        tag = policy.pick(ready, cycle)
        if tag is not None:
            out.append((cycle, tag, queues[tag][pos[tag]]))
            pos[tag] += 1
        cycle += 1
        if cycle > 10 * total + max((max(r, default=0) for r in ready_at.values()), default=0) \
                + policy.period() + policy.starve_cycles:
            raise RuntimeError("schedule does not drain")
    return out
