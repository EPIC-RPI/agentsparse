"""Seeded test cases for cocotb testbenches: index sets and values that reach the edges.

The silicon-only failure of the 2026 case studies lived on a path that contiguous index
sets never take (a bank offset other than zero); seeded scattered sets found it. And a
register whose top bit is never set is a register whose overflow and sign handling were
never tested. This module makes both the default::

    from agentsparse.verify.cases import Cases

    cases = Cases()                       # seed from ASP_SEED, else 1; recorded (below)
    for kind, idx in cases.index_sets(n=N_IN, k=K).items():   # contiguous, strided, scattered
        ...
    xs = cases.values(width=ACT_W, n=N_IN, signed=True)       # top bit set, extremes, random

The seed is written to the testbench report (``agentsparse.flow.tb``), from which the
flow's runner returns it as a note; ``asp gls`` and ``asp mutate`` put it in their records'
``note``. Rerun a failing seed with ``ASP_SEED=<seed> asp regress``. Without NumPy the
helper still works; with it, ``values`` and ``index_sets`` return plain lists either way.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterable

SEED_ENV = "ASP_SEED"
DEFAULT_SEED = 1
KINDS = ("contiguous", "strided", "scattered")


class Cases:
    """One seeded source of cases. ``seed=None`` reads ``ASP_SEED`` (default 1)."""

    def __init__(self, seed: int | None = None, *, record: bool = True) -> None:
        if seed is None:
            seed = int(os.environ.get(SEED_ENV, DEFAULT_SEED))
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        if record:
            record_seed(self.seed)

    @property
    def note(self) -> str:
        return note(self.seed)

    def index_sets(self, n: int, k: int, kinds: Iterable[str] = KINDS) -> dict[str, list[int]]:
        """``k`` distinct indices out of ``range(n)``, one set per kind, each sorted:

        - ``contiguous``: a run starting at a random offset (not always 0);
        - ``strided``: every ``s``-th index from a random start, ``s`` >= 2 when it fits;
        - ``scattered``: a uniform random choice, so neighbouring entries differ by
          arbitrary amounts (the case contiguous sets never exercise).
        """
        if not 0 <= k <= n:
            raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
        out: dict[str, list[int]] = {}
        for kind in kinds:
            if kind == "contiguous":
                start = self.rng.randrange(n - k + 1)
                out[kind] = list(range(start, start + k))
            elif kind == "strided":
                s_max = max(1, (n - 1) // max(1, k - 1)) if k > 1 else n
                stride = self.rng.randint(min(2, s_max), s_max) if s_max >= 2 else 1
                start = self.rng.randrange(n - stride * (k - 1)) if k else 0
                out[kind] = [start + i * stride for i in range(k)]
            elif kind == "scattered":
                out[kind] = sorted(self.rng.sample(range(n), k))
            else:
                raise ValueError(f"unknown kind {kind!r}; kinds are {KINDS}")
        return out

    def edge_values(self, width: int, *, signed: bool = False) -> list[int]:
        """The values that reach the edges of a ``width``-bit register: zero, one, the
        extremes, the top bit alone, all ones, and alternating patterns."""
        lo, hi = (-(1 << (width - 1)), (1 << (width - 1)) - 1) if signed else (0, (1 << width) - 1)
        raw = {0, 1, (1 << width) - 1, 1 << (width - 1), (1 << (width - 1)) - 1,
               int("10" * width, 2) & ((1 << width) - 1), int("01" * width, 2) & ((1 << width) - 1)}
        vals = {_to_signed(v, width) if signed else v for v in raw} | {lo, hi}
        if signed:
            vals |= {-1, lo + 1}
        return sorted(v for v in vals if lo <= v <= hi)

    def values(self, width: int, n: int, *, signed: bool = False,
               top_bit_share: float = 0.5) -> list[int]:
        """``n`` values: the edge values first (as many as fit), then random values of
        which ``top_bit_share`` have the top bit set (negative, when signed)."""
        edges = self.edge_values(width, signed=signed)[:n]
        out = list(edges)
        while len(out) < n:
            v = self.rng.getrandbits(width)
            if self.rng.random() < top_bit_share:
                v |= 1 << (width - 1)
            else:
                v &= ~(1 << (width - 1))
            out.append(_to_signed(v, width) if signed else v)
        self.rng.shuffle(out)
        return out


def _to_signed(v: int, width: int) -> int:
    return v - (1 << width) if v >> (width - 1) & 1 else v


def note(seed: int) -> str:
    return f"seed {seed} ({SEED_ENV}={seed} reproduces)"


def record_seed(seed: int) -> None:
    """Append the seed to the testbench report the flow reads (no-op outside the flow)."""
    from agentsparse.flow.tb import ENV

    path = os.environ.get(ENV)
    if not path:
        return
    with open(path, "a") as fh:
        fh.write(json.dumps({"note": note(seed)}) + "\n")
